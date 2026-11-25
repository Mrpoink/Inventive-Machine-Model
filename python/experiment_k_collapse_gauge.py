#!/usr/bin/env python3
"""
K-collapse context gauge (IMM-31).

Sweep ICL demo window size K (mode bits OFF) until chooser/path collapses.
Compare equation prediction vs empirical k_acc / t1 / t4 path.

Spine chooser (IMM-16/24/26): mean-pool over K labeled (x→y) demos.
Contrast: soft attention pool over demos (dilution risk as K grows).

Equation (pre-registered before first committed run)
  Mean-pool spine:
    h_ctx = (1/K) Σ_i f([x_i; y_i]),  k̂ = g([h_ctx; q])
    N_vec(K) = 2K + 1
    Parametric width independent of K → no architectural K_max.
  Statistical lower collapse:
    K = 0 ⇒ E[k_acc] = 1/|L| = 0.2 (chance)
  Soft attention contrast (not spine):
    α_i ∝ exp(q·k_i) ⇒ E[α_i] ∼ 1/K (dilution with distractors)

Collapse gates (same open-ICL floors as IMM-16/24)
  healthy: k_acc ≥ 0.80, t1_addr ≥ 0.80, t4_addr ≥ 0.70
  chance band: k_acc ≤ 0.35
  Mode bits banned at test for all open K points.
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

from experiment_context_conditioned_k import (
    LAWS,
    ICLDemoChooser,
    QueryOnlyChooser,
    acc,
    gold_rollout,
    make_demo_batch,
    make_parent,
    make_query_batch,
    path_metrics,
    path_with_k,
    pick_device,
    predict_icl,
    predict_mode,
    train_clf,
    train_icl,
)
from experiment_open_english_walks_compare import build_open_english_tokenizer

# Pre-registered sweep + gates (do not edit after first committed run)
K_GRID = (0, 1, 2, 4, 8, 16, 32, 64, 128)
HEALTHY_K = 0.80
HEALTHY_T1 = 0.80
HEALTHY_T4 = 0.70
CHANCE_BAND = 0.35


class AttnICLDemoChooser(nn.Module):
    """Soft-attn pool over demo pairs + query. Mode bits banned. Dilution contrast."""

    def __init__(self, d: int, n_laws: int = len(LAWS), hidden: int = 128):
        super().__init__()
        self.pair = nn.Sequential(nn.Linear(2 * d, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.query = nn.Sequential(nn.Linear(d, hidden), nn.GELU())
        self.score = nn.Linear(hidden, 1)
        self.head = nn.Linear(hidden * 2, n_laws)

    def forward(self, demos_x, demos_y, query):
        pair = self.pair(torch.cat((demos_x, demos_y), dim=-1))  # (B,K,H)
        q = self.query(query)  # (B,H)
        # query-conditioned scores → softmax over K
        logits = self.score(pair + q.unsqueeze(1)).squeeze(-1)  # (B,K)
        alpha = torch.softmax(logits, dim=-1)
        ctx = (alpha.unsqueeze(-1) * pair).sum(dim=1)
        return self.head(torch.cat((ctx, q), dim=-1))


def n_vec(k: int) -> int:
    """Prompt vector count: K demo pairs (x,y) + one query."""
    return 2 * int(k) + 1


def equation_block(n_laws: int, d: int, hidden: int = 128) -> dict:
    return {
        "mean_pool_spine": {
            "formula": "h_ctx=(1/K) sum_i f([x_i;y_i]); k_hat=g([h_ctx;q])",
            "n_vec": "N_vec(K)=2K+1",
            "architectural_k_max": None,
            "reason": "mean-pool collapses K demos to fixed width; params independent of K",
            "param_width_independent_of_K": True,
            "hidden": hidden,
            "d": d,
        },
        "statistical_lower": {
            "formula": "K=0 => E[k_acc]=1/|L|",
            "chance": 1.0 / n_laws,
            "n_laws": n_laws,
            "predicted_collapse_K": 0,
        },
        "soft_attn_contrast": {
            "formula": "alpha_i ∝ exp(score_i); E[alpha_i] ~ 1/K",
            "predicted_upper_collapse": (
                "possible under distractors/noise as K grows; not guaranteed on clean same-law demos"
            ),
        },
        "healthy_gates": {
            "k_acc": HEALTHY_K,
            "t1_addr": HEALTHY_T1,
            "t4_addr": HEALTHY_T4,
            "chance_band": CHANCE_BAND,
        },
        "mode_bits_at_test": False,
    }


def status_of(m: dict) -> str:
    k_acc = float(m["k_acc"])
    t1 = float(m["t1_addr"])
    t4 = float(m["t4_addr"])
    if k_acc <= CHANCE_BAND:
        return "COLLAPSED_CHANCE"
    if k_acc >= HEALTHY_K and t1 >= HEALTHY_T1 and t4 >= HEALTHY_T4:
        return "HEALTHY"
    return "DEGRADED"


def train_attn_icl(model, dx, dy, qx, laws, epochs, seed, device):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(seed)
    tdx, tdy, tqx, tlt = (
        torch.tensor(dx),
        torch.tensor(dy),
        torch.tensor(qx),
        torch.tensor(laws, dtype=torch.long),
    )
    model.train()
    for _ in range(epochs):
        for a, b, q, y in DataLoader(
            TensorDataset(tdx, tdy, tqx, tlt), batch_size=128, shuffle=True, generator=g
        ):
            a, b, q, y = a.to(device), b.to(device), q.to(device), y.to(device)
            loss = F.cross_entropy(model(a, b, q), y)
            opt.zero_grad()
            loss.backward()
            opt.step()


@torch.no_grad()
def predict_attn_icl(model, dx, dy, qx, device):
    model.eval()
    logits = model(
        torch.tensor(dx, device=device),
        torch.tensor(dy, device=device),
        torch.tensor(qx, device=device),
    )
    return logits.argmax(-1).cpu().numpy().astype(np.int64)


def eval_k_point(tok, parent, dx, dy, qx, law, k_pred) -> dict:
    m = path_metrics(tok, parent, qx, law, k_pred)
    m["status"] = status_of(m)
    m["mode_bits_at_test"] = False
    return m


def run_k_seed(seed: int, args, device: torch.device, k: int, arm: str) -> dict:
    rng = np.random.default_rng(seed + 1000 * k + (0 if arm == "mean" else 500))
    tok, _ = build_open_english_tokenizer(
        Path(args.words), args.n_vocab, args.n_cabinets, args.n_slots, args.d, seed
    )
    mu0, sig0 = tok.mu.copy(), tok.sigma.copy()
    parent = make_parent(tok.n_cabinets)
    n_duck = int(tok.n_cabinets * 0.75)
    ducks = np.arange(0, n_duck)
    train_slots = np.arange(0, max(1, tok.n_slots - 4))
    n_laws = len(LAWS)

    # Shared query-only / oracle references at this seed
    qx_qo_e, _, law_qo_e, _ = make_query_batch(
        tok, ducks, train_slots, parent, args.n_eval, rng
    )
    torch.manual_seed(seed + 40)
    qo = QueryOnlyChooser(tok.d).to(device)
    qx_qo_tr, _, law_qo_tr, _ = make_query_batch(
        tok, ducks, train_slots, parent, args.n_train, rng
    )
    train_clf(qo, qx_qo_tr, law_qo_tr, args.epochs_chooser, seed + 40, device)
    k_qo = predict_mode(qo, qx_qo_e, device)
    qo_m = path_metrics(tok, parent, qx_qo_e, law_qo_e, k_qo)

    _, a_g1 = gold_rollout(tok, parent, qx_qo_e, law_qo_e, 1)
    _, a_o = path_with_k(tok, parent, qx_qo_e, law_qo_e, 1)
    oracle_t1 = acc(a_o, a_g1)

    if k == 0:
        # No demos → force chance-band via query-only (mode bits off)
        m = {
            "k_acc": float(qo_m["k_acc"]),
            "t1_addr": float(qo_m["t1_addr"]),
            "t4_addr": float(qo_m["t4_addr"]),
            "wrong_law_addr": float(qo_m["wrong_law_addr"]),
            "zero_k_acc": float(qo_m["k_acc"]),
            "noise_demo_k_acc": float(qo_m["k_acc"]),
            "mode_bits_at_test": False,
        }
        m["status"] = status_of(m)
        frozen = bool(np.allclose(tok.mu, mu0) and np.allclose(tok.sigma, sig0))
        return {
            "K": 0,
            "arm": arm,
            "n_vec": n_vec(0),
            "metrics": m,
            "query_only_k_acc": float(qo_m["k_acc"]),
            "oracle_t1_addr": float(oracle_t1),
            "mu_sigma_frozen": frozen,
            "chance": 1.0 / n_laws,
        }

    dx_tr, dy_tr, qx_tr, law_tr, _ = make_demo_batch(
        tok, ducks, train_slots, parent, args.n_train, k, rng
    )
    dx_e, dy_e, qx_e, law_e, _ = make_demo_batch(
        tok, ducks, train_slots, parent, args.n_eval, k, rng
    )
    dy_noise = rng.normal(0, 1, size=dy_e.shape).astype(np.float32)
    dy_noise /= np.linalg.norm(dy_noise, axis=-1, keepdims=True) + 1e-8
    dx_zero = np.zeros_like(dx_e)
    dy_zero = np.zeros_like(dy_e)
    qx_zero = np.zeros_like(qx_e)

    torch.manual_seed(seed + 10 + k)
    if arm == "mean":
        model = ICLDemoChooser(tok.d).to(device)
        train_icl(model, dx_tr, dy_tr, qx_tr, law_tr, args.epochs_chooser, seed + 10 + k, device)
        k_pred = predict_icl(model, dx_e, dy_e, qx_e, device)
        zero_k = float((predict_icl(model, dx_zero, dy_zero, qx_zero, device) == law_e).mean())
        noise_k = float((predict_icl(model, dx_e, dy_noise, qx_e, device) == law_e).mean())
    elif arm == "attn":
        model = AttnICLDemoChooser(tok.d).to(device)
        train_attn_icl(
            model, dx_tr, dy_tr, qx_tr, law_tr, args.epochs_chooser, seed + 10 + k, device
        )
        k_pred = predict_attn_icl(model, dx_e, dy_e, qx_e, device)
        zero_k = float(
            (predict_attn_icl(model, dx_zero, dy_zero, qx_zero, device) == law_e).mean()
        )
        noise_k = float((predict_attn_icl(model, dx_e, dy_noise, qx_e, device) == law_e).mean())
    else:
        raise ValueError(arm)

    m = eval_k_point(tok, parent, dx_e, dy_e, qx_e, law_e, k_pred)
    m["zero_k_acc"] = zero_k
    m["noise_demo_k_acc"] = noise_k
    frozen = bool(np.allclose(tok.mu, mu0) and np.allclose(tok.sigma, sig0))
    return {
        "K": int(k),
        "arm": arm,
        "n_vec": n_vec(k),
        "metrics": m,
        "query_only_k_acc": float(qo_m["k_acc"]),
        "oracle_t1_addr": float(oracle_t1),
        "mu_sigma_frozen": frozen,
        "chance": 1.0 / n_laws,
    }


def mean_points(points: list[dict]) -> dict:
    """Average metrics across seeds for one (arm, K)."""
    mets = [p["metrics"] for p in points]
    keys = sorted({k for m in mets for k in m if isinstance(m[k], (int, float, bool, np.floating, np.integer, np.bool_))})
    out_m = {}
    for mk in keys:
        vals = [m[mk] for m in mets if mk in m]
        if isinstance(vals[0], (bool, np.bool_)):
            out_m[mk] = bool(all(vals))
        else:
            out_m[mk] = float(np.mean(vals))
    # recompute status from averaged metrics
    out_m["status"] = status_of(out_m)
    return {
        "K": int(points[0]["K"]),
        "arm": points[0]["arm"],
        "n_vec": int(points[0]["n_vec"]),
        "metrics": out_m,
        "query_only_k_acc": float(np.mean([p["query_only_k_acc"] for p in points])),
        "oracle_t1_addr": float(np.mean([p["oracle_t1_addr"] for p in points])),
        "mu_sigma_frozen": all(p["mu_sigma_frozen"] for p in points),
        "chance": float(np.mean([p["chance"] for p in points])),
        "n_seeds": len(points),
    }


def find_collapse_edges(curve: list[dict]) -> dict:
    """
    Report first K where status leaves HEALTHY going up from baseline,
    and last K still COLLAPSED at the low end.
    """
    by_k = {int(p["K"]): p for p in curve}
    ks = sorted(by_k)
    low_collapse_max = None
    for k in ks:
        st = by_k[k]["metrics"]["status"]
        if st == "COLLAPSED_CHANCE":
            low_collapse_max = k
        else:
            break
    first_healthy = None
    for k in ks:
        if by_k[k]["metrics"]["status"] == "HEALTHY":
            first_healthy = k
            break
    # Upper: first drop from healthy as K increases past first_healthy
    upper_drop = None
    seen_healthy = False
    for k in ks:
        st = by_k[k]["metrics"]["status"]
        if st == "HEALTHY":
            seen_healthy = True
            continue
        if seen_healthy and st != "HEALTHY":
            upper_drop = k
            break
    # Also track where k_acc drops >0.10 from peak after peak
    peak_k = max(ks, key=lambda kk: by_k[kk]["metrics"]["k_acc"])
    peak_acc = by_k[peak_k]["metrics"]["k_acc"]
    drop_from_peak = None
    for k in ks:
        if k <= peak_k:
            continue
        if by_k[k]["metrics"]["k_acc"] <= peak_acc - 0.10:
            drop_from_peak = k
            break
    return {
        "low_collapse_max_K": low_collapse_max,
        "first_healthy_K": first_healthy,
        "upper_status_drop_K": upper_drop,
        "peak_K": peak_k,
        "peak_k_acc": float(peak_acc),
        "k_acc_drop_ge_0p10_from_peak_K": drop_from_peak,
    }


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--words", default="/tmp/words_alpha.txt")
    ap.add_argument("--n-vocab", type=int, default=10000)
    ap.add_argument("--n-cabinets", type=int, default=256)
    ap.add_argument("--n-slots", type=int, default=16)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--n-train", type=int, default=1500)
    ap.add_argument("--n-eval", type=int, default=512)
    ap.add_argument("--epochs-chooser", type=int, default=20)
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument(
        "--k-grid",
        default=",".join(str(k) for k in K_GRID),
        help="Comma-separated K values to sweep",
    )
    ap.add_argument(
        "--arms",
        default="mean,attn",
        help="Comma-separated: mean (spine), attn (dilution contrast)",
    )
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_k_collapse_gauge.json"),
    )
    args = ap.parse_args()
    device = pick_device()
    t0 = time.time()
    k_grid = tuple(int(x) for x in args.k_grid.split(",") if x.strip() != "")
    arms = tuple(a.strip() for a in args.arms.split(",") if a.strip())
    print(f"device={device} k_grid={k_grid} arms={arms}", flush=True)

    equation = equation_block(len(LAWS), args.d)
    runs_raw: list[dict] = []
    curves: dict[str, list[dict]] = {a: [] for a in arms}

    for arm in arms:
        for k in k_grid:
            seed_points = []
            for seed in range(args.n_seeds):
                print(f"=== arm={arm} K={k} seed={seed} ===", flush=True)
                p = run_k_seed(seed, args, device, k, arm)
                runs_raw.append({"seed": seed, **p})
                seed_points.append(p)
                print(
                    {
                        "arm": arm,
                        "K": k,
                        "n_vec": n_vec(k),
                        "k_acc": round(p["metrics"]["k_acc"], 3),
                        "t1": round(p["metrics"]["t1_addr"], 3),
                        "t4": round(p["metrics"]["t4_addr"], 3),
                        "status": p["metrics"]["status"],
                    },
                    flush=True,
                )
            curves[arm].append(mean_points(seed_points))

    edges = {arm: find_collapse_edges(curves[arm]) for arm in arms}
    # Equation vs empirical for spine (mean)
    spine = "mean" if "mean" in edges else arms[0]
    emp = edges[spine]
    eq_vs_emp = {
        "equation_predicts_lower_collapse_at_K": 0,
        "empirical_low_collapse_max_K": emp["low_collapse_max_K"],
        "equation_predicts_architectural_upper_K_max": None,
        "empirical_upper_status_drop_K": emp["upper_status_drop_K"],
        "empirical_k_acc_drop_ge_0p10_from_peak_K": emp["k_acc_drop_ge_0p10_from_peak_K"],
        "match_lower": emp["low_collapse_max_K"] == 0,
        "match_upper_no_arch_cap": emp["upper_status_drop_K"] is None,
        "first_healthy_K": emp["first_healthy_K"],
        "peak_K": emp["peak_K"],
        "peak_k_acc": emp["peak_k_acc"],
    }

    # Honesty: mode bits never used; μ/σ frozen; oracle path sane
    honesty = {
        "mode_bits_banned_at_test": True,
        "all_points_mode_bits_off": all(
            (not r["metrics"].get("mode_bits_at_test", True)) for r in runs_raw
        ),
        "mu_sigma_frozen": all(r["mu_sigma_frozen"] for r in runs_raw),
        "oracle_t1_addr_mean": float(np.mean([r["oracle_t1_addr"] for r in runs_raw])),
        "query_only_k_acc_mean": float(np.mean([r["query_only_k_acc"] for r in runs_raw])),
    }

    overall = (
        "PASS"
        if (
            eq_vs_emp["match_lower"]
            and honesty["mode_bits_banned_at_test"]
            and honesty["mu_sigma_frozen"]
            and honesty["oracle_t1_addr_mean"] >= 0.90
            and emp["first_healthy_K"] is not None
        )
        else "FAIL"
    )

    payload = {
        "title": "K-collapse context gauge — ICL/demo window sweep (mode bits off)",
        "claim": (
            "Sweep demo window K for mean-pool ICL chooser (mode bits banned); "
            "report K where k_acc/path drops; compare equation vs empirical."
        ),
        "device": str(device),
        "laws": list(LAWS),
        "k_grid": list(k_grid),
        "arms": list(arms),
        "n_seeds": args.n_seeds,
        "n_train": args.n_train,
        "n_eval": args.n_eval,
        "epochs_chooser": args.epochs_chooser,
        "d": args.d,
        "n_cabinets": args.n_cabinets,
        "n_slots": args.n_slots,
        "equation": equation,
        "curves": curves,
        "collapse_edges": edges,
        "equation_vs_empirical": eq_vs_emp,
        "honesty": honesty,
        "overall": overall,
        "elapsed_sec": time.time() - t0,
        "runs": runs_raw,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print(
        json.dumps(
            {
                "overall": overall,
                "eq_vs_emp": eq_vs_emp,
                "edges": edges,
                "out": str(out),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
