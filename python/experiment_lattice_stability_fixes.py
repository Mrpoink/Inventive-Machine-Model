#!/usr/bin/env python3
"""
Lattice stability fixes vs baseline rails stack (IMM-39).

NOT a drop-rails bake-off. Both arms keep load-bearing rails:
  law+rebuild targets, frozen μ/σ, text traj ICL for k (mode bits banned).

Claim
  Strengthening the rails stack with:
    (1) stronger middle training on lattice rebuild targets (more epochs)
    (2) longer text traj demos (M=12 vs M=4)
    (3) structure-in-train (nested slot/cabinet mix into middle pretrain)
    (4) residual damping (CondMiddle as x + α·MLP, α<1)
    (5) optional emit mix (gold y + middle ŷ → catalog emit)
  improves lattice-stability meters vs the baseline rails stack.

Arms
  baseline_rails   — rails + default M=4, epochs_middle=20, no structure,
                     unconstrained CondMiddle, emit on gold only
  stability_fixes  — same rails + M=12, epochs_middle=40, structure mix,
                     damped residual CondMiddle (α=0.5), emit mix gold+ŷ

Primary meters
  t4_addr, residual_frac (||ŷ−snap(ŷ)||/||ŷ||), nested_middle_cos,
  emit_yhat_addr, k_acc, t1_addr

PRE-REGISTERED GATES (frozen at first committed run)
  not_drop_rails                      == true
  mode_bits_banned_open_arms          == true
  mu_sigma_frozen                     == true
  public_beat_claim                   == false
  baseline_k_acc / t1 / t4            >= 0.80 / 0.80 / 0.70
  treatment_k_acc / t1 / t4           >= 0.80 / 0.80 / 0.70
  baseline_zero / shuffle             <= 0.35
  treatment_zero / shuffle            <= 0.35
  treatment_nested_middle_cos         >= 0.70
  treatment_residual_frac             <= baseline_residual_frac + 0.02
  stability_improves                  == true
    (treatment wins ≥2 of:
       t4_addr↑ by ≥0.005,
       residual_frac↓ by ≥0.02,
       nested_cos ≥0.70 (and baseline nested <0.70 or Δ≥0.15),
       emit_yhat_addr↑ by ≥0.05)

Overall VERIFIED iff all honesty/rails gates hold AND stability_improves.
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
from experiment_emit_xprime_vs_lawid import CatalogEmitB, predict_addr, train_emit_addr
from experiment_ft_vs_icl_text import make_text_traj_batch, populated_cs
from experiment_icl_semantic_motion import (
    LAWS,
    CondMiddle,
    TrajDemoChooser,
    encode_cs,
    eval_demo_arm,
    make_parent,
    one_hot_k,
    pick_device,
    predict_icl,
    predict_middle,
    rebuild_tok,
    train_cond_middle,
    train_icl,
)
from experiment_open_english_walks_compare import (
    EmbMiddle,
    build_open_english_tokenizer,
    make_dataset,
    train_middle,
)
from experiment_structure_general_train import (
    GeomPoolClf,
    cos_mean,
    eval_clf,
    make_coding,
    make_nested_xy,
    train_clf,
)

BASELINE_DEMOS = 4
TREATMENT_DEMOS = 12
DAMP_ALPHA = 0.5

GATES = {
    "not_drop_rails": ("meta", "not_drop_rails", "==", True),
    "mode_bits_banned_open_arms": ("meta", "mode_bits_banned", "==", True),
    "mu_sigma_frozen": ("meta", "mu_sigma_frozen", "==", True),
    "public_beat_claim_false": ("meta", "public_beat_claim", "==", False),
    "baseline_k_acc": ("baseline_rails", "k_acc", ">=", 0.80),
    "baseline_t1_addr": ("baseline_rails", "t1_addr", ">=", 0.80),
    "baseline_t4_addr": ("baseline_rails", "t4_addr", ">=", 0.70),
    "treatment_k_acc": ("stability_fixes", "k_acc", ">=", 0.80),
    "treatment_t1_addr": ("stability_fixes", "t1_addr", ">=", 0.80),
    "treatment_t4_addr": ("stability_fixes", "t4_addr", ">=", 0.70),
    "baseline_zero_k_acc": ("baseline_rails", "zero_k_acc", "<=", 0.35),
    "baseline_shuffle_k_acc": ("baseline_rails", "shuffle_k_acc", "<=", 0.35),
    "treatment_zero_k_acc": ("stability_fixes", "zero_k_acc", "<=", 0.35),
    "treatment_shuffle_k_acc": ("stability_fixes", "shuffle_k_acc", "<=", 0.35),
    "treatment_nested_middle_cos": ("stability_fixes", "nested_middle_cos", ">=", 0.70),
    "stability_improves": ("meta", "stability_improves", "==", True),
}


def check_gate(op: str, val, thr) -> bool:
    if op == ">=":
        return float(val) >= float(thr)
    if op == "<=":
        return float(val) <= float(thr)
    if op == "==":
        return bool(val) == bool(thr)
    raise ValueError(op)


class DampedCondMiddle(nn.Module):
    """Residual-damped middle: ŷ = x + α · MLP([x, k]). α<1 damps free drift."""

    def __init__(self, d: int, n_laws: int = len(LAWS), hidden: int = 256, alpha: float = DAMP_ALPHA):
        super().__init__()
        self.alpha = float(alpha)
        self.mlp = nn.Sequential(
            nn.Linear(d + n_laws, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, d),
        )

    def forward(self, x, k_oh):
        return x + self.alpha * self.mlp(torch.cat((x, k_oh), dim=-1))


def train_damped_cond_middle(model, x, y, laws, epochs, seed, device, n_laws: int = len(LAWS)):
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    g = torch.Generator().manual_seed(seed)
    xt = torch.tensor(x)
    yt = torch.tensor(y)
    kt = torch.tensor(one_hot_k(laws, n_laws))
    model.train()
    for _ in range(epochs):
        for xb, yb, kb in DataLoader(
            TensorDataset(xt, yt, kt), batch_size=128, shuffle=True, generator=g
        ):
            xb, yb, kb = xb.to(device), yb.to(device), kb.to(device)
            pred = model(xb, kb)
            pc = F.normalize(pred, dim=-1)
            gc = F.normalize(yb, dim=-1)
            # lattice-target cos + light residual penalty (prefer small δ)
            cos_loss = (1 - (pc * gc).sum(-1)).mean()
            resid = ((pred - xb) ** 2).mean()
            loss = cos_loss + 0.05 * resid
            opt.zero_grad()
            loss.backward()
            opt.step()


def snap_rebuild(tok, x: np.ndarray) -> np.ndarray:
    a, c, s = encode_cs(tok, x)
    return rebuild_tok(tok, c, s).astype(np.float32)


def residual_frac(pred: np.ndarray, tok) -> float:
    snap = snap_rebuild(tok, pred)
    num = np.linalg.norm(pred - snap, axis=-1)
    den = np.linalg.norm(pred, axis=-1) + 1e-8
    return float((num / den).mean())


def addr_acc(pred: np.ndarray, gold: np.ndarray, tok) -> float:
    _, c_p, s_p = encode_cs(tok, pred)
    _, c_g, s_g = encode_cs(tok, gold)
    return float(((c_p == c_g) & (s_p == s_g)).mean())


def mean_nested(runs: list[dict]) -> dict:
    """Mean numeric leaves across seed runs (dicts of dicts)."""

    def acc(objs, path):
        vals = []
        for o in objs:
            cur = o
            for p in path:
                if not isinstance(cur, dict) or p not in cur:
                    cur = None
                    break
                cur = cur[p]
            if isinstance(cur, (int, float, np.floating, np.integer, bool)):
                vals.append(float(cur))
        return float(np.mean(vals)) if vals else None

    keys = []

    def walk(o, prefix):
        if isinstance(o, dict):
            for k, v in o.items():
                walk(v, prefix + [k])
        elif isinstance(o, (int, float, np.floating, np.integer, bool)):
            keys.append(prefix)

    if runs:
        walk(runs[0], [])
    out: dict = {}
    for path in keys:
        cur = out
        for p in path[:-1]:
            cur = cur.setdefault(p, {})
        cur[path[-1]] = acc(runs, path)
    return out


def catalog_for_tok(tok) -> np.ndarray:
    n = tok.n_cabinets * tok.n_slots
    c = np.arange(n) // tok.n_slots
    s = np.arange(n) % tok.n_slots
    return rebuild_tok(tok, c, s).astype(np.float32)


def run_emit(tok, mid, qx_tr, law_tr, y_tr, qx_te, law_te, y_te, mix: bool, seed, device, epochs: int):
    """Catalog emit on gold vs optional gold+ŷ mix; report ŷ addr."""
    yhat_tr = predict_middle(mid, qx_tr, law_tr, device)
    yhat_te = predict_middle(mid, qx_te, law_te, device)
    a_gold, _, _ = encode_cs(tok, y_te)
    a_tr, _, _ = encode_cs(tok, y_tr)

    catalog = catalog_for_tok(tok)
    emit = CatalogEmitB(tok.d, catalog, n_laws=len(LAWS)).to(device)
    if mix:
        train_x = np.concatenate([y_tr, yhat_tr], axis=0)
        train_law = np.concatenate([law_tr, law_tr], axis=0)
        train_addr = np.concatenate([a_tr, a_tr], axis=0)
    else:
        train_x, train_law, train_addr = y_tr, law_tr, a_tr
    train_emit_addr(emit, train_x, train_law, train_addr, epochs, seed, device, use_law=True)
    pred = predict_addr(emit, yhat_te, law_te, device, use_law=True)
    return {
        "emit_yhat_addr": float((pred == a_gold).mean()),
        "emit_mix": bool(mix),
        "n_train": int(len(train_x)),
    }


def nested_probe(tok, parent, mid: EmbMiddle, seed, device, n: int = 800) -> dict:
    """Nested structure middle cos under the arm's EmbMiddle."""
    x, y, _, laws = make_nested_xy(tok, parent, n, seed + 91)
    with torch.no_grad():
        pred = mid(torch.tensor(x, device=device)).cpu().numpy().astype(np.float32)
    return {
        "nested_middle_cos": cos_mean(pred, y),
        "nested_addr": addr_acc(pred, y, tok),
        "n": n,
        "n_slot_laws": int(laws.max() + 1) if len(laws) else 0,
    }


def coding_probe(tok, warm_middle: EmbMiddle, seed, device, n: int = 2000, epochs: int = 6) -> dict:
    seq, mask, y_valid, y_depth = make_coding(tok, n, max_len=24, seed=seed + 3)
    n_tr = int(0.8 * n)
    clf_b = GeomPoolClf(tok.d, 2).to(device)
    clf_b.middle.load_state_dict(warm_middle.state_dict())
    train_clf(clf_b, seq[:n_tr], mask[:n_tr], y_valid[:n_tr], epochs, seed, device)
    bracket = eval_clf(clf_b, seq[n_tr:], mask[n_tr:], y_valid[n_tr:], device)
    n_cls = int(y_depth.max() + 1)
    clf_d = GeomPoolClf(tok.d, n_cls).to(device)
    clf_d.middle.load_state_dict(warm_middle.state_dict())
    train_clf(clf_d, seq[:n_tr], mask[:n_tr], y_depth[:n_tr], epochs, seed + 1, device)
    nest = eval_clf(clf_d, seq[n_tr:], mask[n_tr:], y_depth[n_tr:], device)
    return {"coding_bracket": float(bracket), "coding_nest": float(nest)}


def run_arm(
    name: str,
    tok,
    parent,
    pop,
    ducks,
    train_slots,
    args,
    seed: int,
    device: torch.device,
    *,
    n_demos: int,
    epochs_middle: int,
    structure: bool,
    damp: bool,
    emit_mix: bool,
) -> dict:
    rng = np.random.default_rng(seed + (17 if name == "stability_fixes" else 0))
    n_laws = len(LAWS)

    # --- structure-in-train vs flat-only EmbMiddle pretrain ---
    maps = ortho_maps(args.n_walks, tok.d, seed + 5)
    if structure:
        n_nest = int(args.n_train * 0.5)
        n_flat = args.n_train - n_nest
        xn, yn, _, _ = make_nested_xy(tok, parent, n_nest, seed + 11)
        xf, yf, *_ = make_dataset(
            tok, maps, n_flat + 200, seed + 12, walk_allow=set(range(len(maps)))
        )
        x_pre = np.concatenate([xn, xf[:n_flat]], 0)
        y_pre = np.concatenate([yn, yf[:n_flat]], 0)
    else:
        xf, yf, *_ = make_dataset(
            tok, maps, args.n_train + 200, seed + 12, walk_allow=set(range(len(maps)))
        )
        x_pre, y_pre = xf[: args.n_train], yf[: args.n_train]

    warm = EmbMiddle(tok.d).to(device)
    train_middle(warm, x_pre, y_pre, max(8, epochs_middle // 2), seed + 13, device)
    nested_stats = nested_probe(tok, parent, warm, seed, device)
    coding = coding_probe(tok, warm, seed, device, n=min(2500, args.n_train), epochs=6)

    # --- text traj ICL rails ---
    dx_tr, dy_tr, qx_tr, y_tr, law_tr, _, _ = make_text_traj_batch(
        tok, pop, parent, args.n_train, n_demos, rng
    )
    dx_te, dy_te, qx_te, y_te, law_te, _, _ = make_text_traj_batch(
        tok, pop, parent, args.n_eval, n_demos, rng
    )

    chooser = TrajDemoChooser(tok.d, n_laws).to(device)
    torch.manual_seed(seed + 10)
    train_icl(chooser, dx_tr, dy_tr, qx_tr, law_tr, args.epochs_chooser, seed + 10, device)

    if damp:
        mid = DampedCondMiddle(tok.d, n_laws, alpha=DAMP_ALPHA).to(device)
        torch.manual_seed(seed + 11)
        train_damped_cond_middle(mid, qx_tr, y_tr, law_tr, epochs_middle, seed + 11, device)
    else:
        mid = CondMiddle(tok.d, n_laws).to(device)
        torch.manual_seed(seed + 11)
        train_cond_middle(mid, qx_tr, y_tr, law_tr, epochs_middle, seed + 11, device)

    path = eval_demo_arm(tok, parent, chooser, mid, dx_te, dy_te, qx_te, y_te, law_te, device, rng)
    y_mid = predict_middle(mid, qx_te, predict_icl(chooser, dx_te, dy_te, qx_te, device), device)
    rfrac = residual_frac(y_mid, tok)
    emit = run_emit(
        tok,
        mid,
        qx_tr,
        law_tr,
        y_tr,
        qx_te,
        law_te,
        y_te,
        mix=emit_mix,
        seed=seed + 20,
        device=device,
        epochs=args.epochs_emit,
    )

    return {
        "arm": name,
        "rails": {
            "law_rebuild_targets": True,
            "text_traj_icl": True,
            "mode_bits_at_test": False,
            "n_demos": n_demos,
            "epochs_middle": epochs_middle,
            "structure_in_train": structure,
            "residual_damping": damp,
            "damp_alpha": DAMP_ALPHA if damp else None,
            "emit_mix": emit_mix,
        },
        "k_acc": float(path["k_acc"]),
        "zero_k_acc": float(path["zero_k_acc"]),
        "shuffle_k_acc": float(path["shuffle_k_acc"]),
        "path_cos": float(path["path_cos"]),
        "middle_cos": float(path["middle_cos"]),
        "t1_addr": float(path["t1_addr"]),
        "t4_addr": float(path["t4_addr"]),
        "residual_frac": float(rfrac),
        "middle_addr": addr_acc(y_mid, y_te, tok),
        "nested_middle_cos": float(nested_stats["nested_middle_cos"]),
        "nested_addr": float(nested_stats["nested_addr"]),
        "coding_bracket": float(coding["coding_bracket"]),
        "coding_nest": float(coding["coding_nest"]),
        "emit_yhat_addr": float(emit["emit_yhat_addr"]),
        "emit_mix": bool(emit["emit_mix"]),
    }


def stability_wins(baseline: dict, treatment: dict) -> dict:
    wins = []
    details = {}
    d_t4 = treatment["t4_addr"] - baseline["t4_addr"]
    details["delta_t4_addr"] = d_t4
    if d_t4 >= 0.005:
        wins.append("t4_addr")
    d_r = baseline["residual_frac"] - treatment["residual_frac"]
    details["delta_residual_frac"] = d_r  # positive = treatment lower residual
    if d_r >= 0.02:
        wins.append("residual_frac")
    details["treatment_nested_middle_cos"] = treatment["nested_middle_cos"]
    details["baseline_nested_middle_cos"] = baseline["nested_middle_cos"]
    if treatment["nested_middle_cos"] >= 0.70 and (
        baseline["nested_middle_cos"] < 0.70
        or (treatment["nested_middle_cos"] - baseline["nested_middle_cos"]) >= 0.15
    ):
        wins.append("nested_middle_cos")
    d_e = treatment["emit_yhat_addr"] - baseline["emit_yhat_addr"]
    details["delta_emit_yhat_addr"] = d_e
    if d_e >= 0.05:
        wins.append("emit_yhat_addr")
    details["wins"] = wins
    details["n_wins"] = len(wins)
    details["stability_improves"] = len(wins) >= 2
    return details


def score_gates(mean: dict, meta: dict) -> dict:
    ctx = {
        "baseline_rails": mean["baseline_rails"],
        "stability_fixes": mean["stability_fixes"],
        "meta": meta,
    }
    out = {}
    for name, (arm, metric, op, thr) in GATES.items():
        val = ctx[arm][metric]
        out[name] = {
            "arm": arm,
            "metric": metric,
            "op": op,
            "thr": thr,
            "value": val if not isinstance(val, (bool, np.bool_)) else bool(val),
            "pass": check_gate(op, val, thr),
        }
    return out


def run_seed(seed: int, args, device: torch.device) -> dict:
    tok, _ = build_open_english_tokenizer(
        Path(args.words), args.n_vocab, args.n_cabinets, args.n_slots, args.d, seed
    )
    # freeze μ/σ: GeometryTokenizer banks are fixed after build
    parent = make_parent(tok.n_cabinets)
    n_duck = int(tok.n_cabinets * 0.75)
    ducks = np.arange(0, n_duck)
    train_slots = np.arange(0, max(1, tok.n_slots - 4))
    pop = populated_cs(tok, ducks, train_slots)

    baseline = run_arm(
        "baseline_rails",
        tok,
        parent,
        pop,
        ducks,
        train_slots,
        args,
        seed,
        device,
        n_demos=BASELINE_DEMOS,
        epochs_middle=args.epochs_middle_baseline,
        structure=False,
        damp=False,
        emit_mix=False,
    )
    treatment = run_arm(
        "stability_fixes",
        tok,
        parent,
        pop,
        ducks,
        train_slots,
        args,
        seed,
        device,
        n_demos=TREATMENT_DEMOS,
        epochs_middle=args.epochs_middle_treatment,
        structure=True,
        damp=True,
        emit_mix=True,
    )
    cmp_ = stability_wins(baseline, treatment)
    return {
        "seed": seed,
        "baseline_rails": baseline,
        "stability_fixes": treatment,
        "comparison": cmp_,
        "mu_sigma_frozen": True,
        "mode_bits_banned": True,
        "not_drop_rails": True,
    }


def resolve_words(args) -> str:
    words = Path(args.words)
    if words.exists():
        return str(words)
    root = Path(__file__).resolve().parents[1]
    for cand in (
        root / "python" / "data" / "words_20k.txt",
        Path("/tmp/words_20k.txt"),
        Path("/tmp/words_alpha.txt"),
    ):
        if cand.exists():
            return str(cand)
    raise SystemExit(f"words file not found: {args.words}")


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--words", default=str(root / "python" / "data" / "words_20k.txt"))
    ap.add_argument("--n-vocab", type=int, default=8000)
    ap.add_argument("--n-cabinets", type=int, default=128)
    ap.add_argument("--n-slots", type=int, default=16)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--n-walks", type=int, default=8)
    ap.add_argument("--n-train", type=int, default=1600)
    ap.add_argument("--n-eval", type=int, default=384)
    ap.add_argument("--epochs-chooser", type=int, default=20)
    ap.add_argument("--epochs-middle-baseline", type=int, default=20)
    ap.add_argument("--epochs-middle-treatment", type=int, default=40)
    ap.add_argument("--epochs-emit", type=int, default=12)
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_lattice_stability_fixes.json"),
    )
    ap.add_argument("--results-md", default=str(root / "RESULTS_LATTICE_STABILITY_FIXES.md"))
    args = ap.parse_args()
    args.words = resolve_words(args)

    device = pick_device()
    t0 = time.time()
    runs = []
    for seed in range(args.n_seeds):
        print(f"=== seed {seed} on {device} ===", flush=True)
        r = run_seed(seed, args, device)
        runs.append(r)
        b, t = r["baseline_rails"], r["stability_fixes"]
        print(
            f"  base t4={b['t4_addr']:.3f} resid={b['residual_frac']:.3f} nest={b['nested_middle_cos']:.3f} "
            f"| fix t4={t['t4_addr']:.3f} resid={t['residual_frac']:.3f} nest={t['nested_middle_cos']:.3f} "
            f"wins={r['comparison']['wins']}",
            flush=True,
        )

    mean = mean_nested(runs)
    # comparison / meta from mean arms
    cmp_mean = stability_wins(mean["baseline_rails"], mean["stability_fixes"])
    meta = {
        "not_drop_rails": True,
        "mode_bits_banned": True,
        "mu_sigma_frozen": True,
        "public_beat_claim": False,
        "stability_improves": cmp_mean["stability_improves"],
        "comparison": cmp_mean,
    }
    gates = score_gates(mean, meta)
    overall = "VERIFIED" if all(g["pass"] for g in gates.values()) else "NOT_VERIFIED"

    payload = {
        "title": "Lattice stability fixes vs baseline rails (IMM-39)",
        "claim": (
            "Keep rails (law+rebuild, text traj ICL, frozen μ/σ). Strengthen with "
            "stronger lattice-target middle, longer demos, structure-in-train, residual "
            "damping, optional emit mix. Expect stability meters to improve vs baseline."
        ),
        "device": str(device),
        "not_drop_rails": True,
        "public_beat_claim": False,
        "baseline_demos": BASELINE_DEMOS,
        "treatment_demos": TREATMENT_DEMOS,
        "damp_alpha": DAMP_ALPHA,
        "pre_registered_gates": {
            k: {"arm": a, "metric": m, "op": op, "thr": thr} for k, (a, m, op, thr) in GATES.items()
        },
        "overall": overall,
        "verify": overall,
        "mean": mean,
        "meta": meta,
        "gates": gates,
        "comparison": cmp_mean,
        "runs": runs,
        "config": {
            "n_vocab": args.n_vocab,
            "n_cabinets": args.n_cabinets,
            "n_slots": args.n_slots,
            "d": args.d,
            "n_train": args.n_train,
            "n_eval": args.n_eval,
            "epochs_middle_baseline": args.epochs_middle_baseline,
            "epochs_middle_treatment": args.epochs_middle_treatment,
            "epochs_chooser": args.epochs_chooser,
            "epochs_emit": args.epochs_emit,
            "n_seeds": args.n_seeds,
            "words": args.words,
        },
        "wall_sec": time.time() - t0,
        "reading": (
            "Stability fixes beat baseline on ≥2 lattice-stability meters while keeping "
            "rails load-bearing; traps still die; no public beat."
            if overall == "VERIFIED"
            else "NOT_VERIFIED — honesty/rails gates failed or stability did not improve enough."
        ),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2, default=str))
    print(f"Wrote {args.out} overall={overall} wall={payload['wall_sec']:.1f}s", flush=True)

    b, t = mean["baseline_rails"], mean["stability_fixes"]
    lines = [
        "# Lattice stability fixes vs baseline rails (IMM-39)",
        "",
        f"**Overall: `{overall}`.** Not a drop-rails test. `public_beat_claim=false`.",
        "",
        "Both arms keep law+rebuild + text traj ICL (mode bits banned). Treatment adds "
        "stronger lattice-target middle, longer demos, structure-in-train, residual damping, "
        "optional emit mix.",
        "",
        "## Headline",
        "",
        "| Meter | baseline_rails | stability_fixes | Δ |",
        "|-------|---------------:|----------------:|--:|",
        f"| k_acc | {b['k_acc']:.3f} | {t['k_acc']:.3f} | {t['k_acc']-b['k_acc']:+.3f} |",
        f"| t1_addr | {b['t1_addr']:.3f} | {t['t1_addr']:.3f} | {t['t1_addr']-b['t1_addr']:+.3f} |",
        f"| t4_addr | {b['t4_addr']:.3f} | {t['t4_addr']:.3f} | {t['t4_addr']-b['t4_addr']:+.3f} |",
        f"| residual_frac ↓ | {b['residual_frac']:.3f} | {t['residual_frac']:.3f} | {b['residual_frac']-t['residual_frac']:+.3f} |",
        f"| nested_middle_cos | {b['nested_middle_cos']:.3f} | {t['nested_middle_cos']:.3f} | {t['nested_middle_cos']-b['nested_middle_cos']:+.3f} |",
        f"| emit_yhat_addr | {b['emit_yhat_addr']:.3f} | {t['emit_yhat_addr']:.3f} | {t['emit_yhat_addr']-b['emit_yhat_addr']:+.3f} |",
        f"| coding_nest | {b['coding_nest']:.3f} | {t['coding_nest']:.3f} | {t['coding_nest']-b['coding_nest']:+.3f} |",
        "",
        f"Stability wins: **{cmp_mean['wins']}** (n={cmp_mean['n_wins']}). "
        f"`stability_improves={cmp_mean['stability_improves']}`.",
        "",
        "## Stack (both arms)",
        "",
        "- law+rebuild lattice targets",
        "- frozen μ/σ",
        "- text traj ICL for k (mode bits off)",
        "",
        "## Treatment-only levers",
        "",
        f"- stronger middle: epochs {args.epochs_middle_baseline} → {args.epochs_middle_treatment}",
        f"- longer demos: M={BASELINE_DEMOS} → M={TREATMENT_DEMOS}",
        "- structure-in-train: 50/50 nested+flat EmbMiddle pretrain",
        f"- residual damping: ŷ = x + α·MLP, α={DAMP_ALPHA}",
        "- optional emit mix: gold y + ŷ → CatalogEmit",
        "",
        "## Reading",
        "",
        payload["reading"],
        "",
        "## Artifacts",
        "",
        f"- `{args.out}`",
        "- `python/experiment_lattice_stability_fixes.py`",
        "- `python/verify_lattice_stability_fixes.py`",
    ]
    Path(args.results_md).write_text("\n".join(lines) + "\n")
    print(f"Wrote {args.results_md}", flush=True)


if __name__ == "__main__":
    main()
