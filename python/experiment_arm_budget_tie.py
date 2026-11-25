#!/usr/bin/env python3
"""
Arm time/space + minimal train-budget-to-tie (IMM-28).

(1) Profile all_sup / half_sup / half_icl / icl_only for geom vs matched ComposeTF
    (wall, params, peak RSS, peak GPU mem).
(2) Same arm regimes on long-context / coding / CoT proxies (honest lattice shapes).
(3) Sweep (n_train, epochs) on fair all_sup; report minimal budget where geom ties TF.

GPU: --tier light → expect CUDA_VISIBLE_DEVICES=1 (3060);
      --tier heavy → expect CUDA_VISIBLE_DEVICES=0 (5070).

Adversarial: continuity anchors, leak not a beat, public_beat_claim=false unless real.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from experiment_controlled_emb_loop13_icl_tokenizer import apply_map, ortho_maps
from experiment_fair_tf_benchmark import (
    ComposeTF,
    build_episodes,
    count_params,
    eval_middle_pred,
    eval_procrustes_episodes,
    eval_tf_icl,
    eval_tf_supervised,
    profile_train_eval,
    score,
    train_tf_icl,
    train_tf_supervised,
)
from experiment_open_english_walks_compare import (
    EmbMiddle,
    build_open_english_tokenizer,
    make_dataset,
    train_middle,
)
from experiment_scale_general_tasks import (
    ComposeTFClf,
    GeomPoolClf,
    GeomSeqLast,
    eval_clf,
    eval_seq_pred,
    make_coding,
    make_cot,
    train_clf,
    train_seq_pred,
)


WORLD = dict(
    n_vocab=20000,
    n_cabinets=256,
    n_slots=16,
    d=64,
    n_walks=8,
    n_train=10000,
    n_test=2500,
    epochs=20,
    icl_epochs=40,
    k_icl=32,
    n_icl_eps=256,
    n_icl_train_eps=64,
)


def physical_gpu_info() -> dict:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    phys = (
        int(visible.split(",")[0])
        if visible.strip() != ""
        else (0 if torch.cuda.is_available() else None)
    )
    name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,name", "--format=csv,noheader"],
            text=True,
        )
        for row in out.strip().splitlines():
            idx, nm = [p.strip() for p in row.split(",", 1)]
            if phys is not None and int(idx) == phys:
                name = nm
                break
    except (subprocess.CalledProcessError, FileNotFoundError, ValueError):
        pass
    return {
        "cuda_visible_devices": visible or None,
        "physical_gpu_index": phys,
        "gpu_name": name,
        "torch_device": "cuda:0" if torch.cuda.is_available() else "cpu",
        "hostname": os.uname().nodename if hasattr(os, "uname") else None,
    }


def mean_path(runs, path: str) -> float:
    keys = path.split(".")
    vals = []
    for r in runs:
        cur = r
        for k in keys:
            cur = cur[k]
        vals.append(float(cur))
    return float(np.mean(vals))


def mean_ts(runs, arm: str, model: str, key: str):
    vals = []
    for r in runs:
        v = r[arm]["time_space"][model].get(key)
        if v is None:
            return None
        vals.append(float(v))
    return float(np.mean(vals))


def summarize_ts(runs, arm: str) -> dict:
    g_train = mean_ts(runs, arm, "geom", "train_sec")
    t_train = mean_ts(runs, arm, "tf", "train_sec")
    speedup = None
    if g_train and t_train and g_train > 0:
        speedup = float(
            np.mean(
                [
                    r[arm]["time_space"]["tf"]["train_sec"]
                    / max(1e-9, r[arm]["time_space"]["geom"]["train_sec"])
                    for r in runs
                ]
            )
        )
    return {
        "geom_params": mean_ts(runs, arm, "geom", "params"),
        "tf_params": mean_ts(runs, arm, "tf", "params"),
        "geom_train_sec": g_train,
        "tf_train_sec": t_train,
        "geom_eval_sec": mean_ts(runs, arm, "geom", "eval_sec"),
        "tf_eval_sec": mean_ts(runs, arm, "tf", "eval_sec"),
        "geom_total_sec": mean_ts(runs, arm, "geom", "total_sec"),
        "tf_total_sec": mean_ts(runs, arm, "tf", "total_sec"),
        "geom_peak_rss_mb": mean_ts(runs, arm, "geom", "peak_rss_mb"),
        "tf_peak_rss_mb": mean_ts(runs, arm, "tf", "peak_rss_mb"),
        "geom_gpu_peak_mem_mb": mean_ts(runs, arm, "geom", "gpu_peak_mem_mb"),
        "tf_gpu_peak_mem_mb": mean_ts(runs, arm, "tf", "gpu_peak_mem_mb"),
        "train_speedup_geom_over_tf": speedup,
    }


def build_world(words: Path, seed: int, n_train: int, n_test: int):
    tok, ameta = build_open_english_tokenizer(
        words,
        WORLD["n_vocab"],
        WORLD["n_cabinets"],
        WORLD["n_slots"],
        WORLD["d"],
        seed,
    )
    maps = ortho_maps(WORLD["n_walks"], WORLD["d"], seed + 7)
    all_w = set(range(WORLD["n_walks"]))
    train_w = set(range(0, WORLD["n_walks"], 2))
    held_w = all_w - train_w
    x, y, wid, *_ = make_dataset(tok, maps, n_train + n_test, seed + 2, walk_allow=all_w)
    rng = np.random.default_rng(seed + 3)
    perm = rng.permutation(len(x))
    tr, te = perm[:n_train], perm[n_train : n_train + n_test]
    tr_half = tr[np.isin(wid[tr], list(train_w))]
    te_held = te[np.isin(wid[te], list(held_w))]
    te_seen = te[np.isin(wid[te], list(train_w))]
    return {
        "tok": tok,
        "ameta": ameta,
        "maps": maps,
        "train_w": train_w,
        "held_w": held_w,
        "x": x,
        "y": y,
        "wid": wid,
        "tr": tr,
        "te": te,
        "tr_half": tr_half,
        "te_held": te_held,
        "te_seen": te_seen,
    }


def run_walk_arms(words: Path, seed: int, device, *, epochs: int | None = None) -> dict:
    """Four arms with time/space on fair world (or overridden epochs)."""
    ep = WORLD["epochs"] if epochs is None else epochs
    w = build_world(words, seed, WORLD["n_train"], WORLD["n_test"])
    tok, x, y, wid = w["tok"], w["x"], w["y"], w["wid"]
    tr, tr_half, te_held = w["tr"], w["tr_half"], w["te_held"]
    train_w, held_w = w["train_w"], w["held_w"]
    k = WORLD["k_icl"]
    n_eps = WORLD["n_icl_eps"]

    m_ref = EmbMiddle(WORLD["d"])
    tf_ref = ComposeTF(WORLD["d"])
    out: dict = {
        "seed": seed,
        "params": {
            "emb_middle": count_params(m_ref),
            "compose_tf": count_params(tf_ref),
            "ratio_tf_over_middle": count_params(tf_ref) / max(1, count_params(m_ref)),
        },
        "assignment_rt": w["ameta"]["roundtrip_factorized"],
    }

    # --- all_sup ---
    torch.manual_seed(seed + 17)
    m_all = EmbMiddle(WORLD["d"]).to(device)
    holder: dict = {}

    def _tg():
        train_middle(m_all, x[tr], y[tr], ep, seed, device)

    def _eg():
        holder["g"] = score(tok, eval_middle_pred(m_all, x[te_held], device), y[te_held])

    g_ts = profile_train_eval(name="geom", params=count_params(m_all), train_fn=_tg, eval_fn=_eg)

    torch.manual_seed(seed + 18)
    tf_all = ComposeTF(WORLD["d"]).to(device)

    def _tt():
        train_tf_supervised(tf_all, x[tr], y[tr], ep, seed, device)

    def _et():
        holder["t"] = score(tok, eval_tf_supervised(tf_all, x[te_held], device), y[te_held])

    t_ts = profile_train_eval(name="tf", params=count_params(tf_all), train_fn=_tt, eval_fn=_et)
    out["all_sup"] = {
        "geom": holder["g"],
        "tf": holder["t"],
        "time_space": {"geom": g_ts, "tf": t_ts},
    }

    # --- half_sup ---
    torch.manual_seed(seed + 19)
    m_half = EmbMiddle(WORLD["d"]).to(device)
    holder = {}

    def _tg2():
        train_middle(m_half, x[tr_half], y[tr_half], ep, seed, device)

    def _eg2():
        holder["g"] = score(tok, eval_middle_pred(m_half, x[te_held], device), y[te_held])

    g_ts = profile_train_eval(name="geom", params=count_params(m_half), train_fn=_tg2, eval_fn=_eg2)

    torch.manual_seed(seed + 20)
    tf_half = ComposeTF(WORLD["d"]).to(device)

    def _tt2():
        train_tf_supervised(tf_half, x[tr_half], y[tr_half], ep, seed, device)

    def _et2():
        holder["t"] = score(tok, eval_tf_supervised(tf_half, x[te_held], device), y[te_held])

    t_ts = profile_train_eval(name="tf", params=count_params(tf_half), train_fn=_tt2, eval_fn=_et2)
    out["half_sup"] = {
        "geom": holder["g"],
        "tf": holder["t"],
        "time_space": {"geom": g_ts, "tf": t_ts},
    }

    # --- half_icl (geom=Procrustes; TF=warmstart + meta-ICL) ---
    ep_held = build_episodes(x, y, wid, held_w, k, n_eps, np.random.default_rng(seed + 50))
    sx, sy, qx, qy = ep_held

    def _tg3():
        # closed-form: no parameter train; still time the solve over episodes
        holder["g_pred"] = eval_procrustes_episodes(sx, sy, qx)

    def _eg3():
        holder["g"] = score(tok, holder["g_pred"], qy)

    holder = {}
    g_ts = profile_train_eval(
        name="geom",
        params=0,  # closed-form
        train_fn=_tg3,
        eval_fn=_eg3,
    )

    torch.manual_seed(seed + 21)
    tf_icl = ComposeTF(WORLD["d"], max_len=2 * k + 1).to(device)
    holder_t: dict = {}

    def _tt3():
        train_tf_supervised(tf_icl, x[tr_half], y[tr_half], max(5, ep // 2), seed, device)
        train_tf_icl(
            tf_icl,
            x[tr_half],
            y[tr_half],
            wid[tr_half],
            train_w,
            k,
            WORLD["icl_epochs"],
            WORLD["n_icl_train_eps"],
            seed + 9,
            device,
        )

    def _et3():
        holder_t["t"] = score(tok, eval_tf_icl(tf_icl, sx, sy, qx, device), qy)

    t_ts = profile_train_eval(
        name="tf", params=count_params(tf_icl), train_fn=_tt3, eval_fn=_et3
    )
    out["half_icl"] = {
        "k": k,
        "geom": holder["g"],
        "tf": holder_t["t"],
        "time_space": {"geom": g_ts, "tf": t_ts},
        "note": "geom=Procrustes closed-form; tf=half_sup warmstart + meta-ICL",
    }

    # --- icl_only (geom=Procrustes; TF=meta-ICL with NO supervised warmstart) ---
    holder = {}

    def _tg4():
        holder["g_pred"] = eval_procrustes_episodes(sx, sy, qx)

    def _eg4():
        holder["g"] = score(tok, holder["g_pred"], qy)

    g_ts = profile_train_eval(name="geom", params=0, train_fn=_tg4, eval_fn=_eg4)

    torch.manual_seed(seed + 22)
    tf_only = ComposeTF(WORLD["d"], max_len=2 * k + 1).to(device)
    holder_t = {}

    def _tt4():
        train_tf_icl(
            tf_only,
            x[tr_half],
            y[tr_half],
            wid[tr_half],
            train_w,
            k,
            WORLD["icl_epochs"],
            WORLD["n_icl_train_eps"],
            seed + 11,
            device,
        )

    def _et4():
        holder_t["t"] = score(tok, eval_tf_icl(tf_only, sx, sy, qx, device), qy)

    t_ts = profile_train_eval(
        name="tf", params=count_params(tf_only), train_fn=_tt4, eval_fn=_et4
    )
    out["icl_only"] = {
        "k": k,
        "geom": holder["g"],
        "tf": holder_t["t"],
        "time_space": {"geom": g_ts, "tf": t_ts},
        "note": "geom=Procrustes; tf=meta-ICL only (no supervised warmstart)",
    }

    print(
        f"  seed{seed} all={out['all_sup']['geom']['acc_cos80']:.3f}/"
        f"{out['all_sup']['tf']['acc_cos80']:.3f} "
        f"half={out['half_sup']['geom']['acc_cos80']:.3f}/"
        f"{out['half_sup']['tf']['acc_cos80']:.3f} "
        f"hicl={out['half_icl']['geom']['acc_cos80']:.3f}/"
        f"{out['half_icl']['tf']['acc_cos80']:.3f} "
        f"icl0={out['icl_only']['geom']['acc_cos80']:.3f}/"
        f"{out['icl_only']['tf']['acc_cos80']:.3f}",
        flush=True,
    )
    del m_all, tf_all, m_half, tf_half, tf_icl, tf_only
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def all_sup_at_budget(
    words: Path, seed: int, device, n_train: int, epochs: int, n_test: int = 2500
) -> dict:
    """Single all_sup cell for budget sweep (profiled)."""
    w = build_world(words, seed, n_train, n_test)
    tok, x, y = w["tok"], w["x"], w["y"]
    tr, te_held = w["tr"], w["te_held"]
    holder: dict = {}

    torch.manual_seed(seed + 17)
    m = EmbMiddle(WORLD["d"]).to(device)

    def _tg():
        train_middle(m, x[tr], y[tr], epochs, seed, device)

    def _eg():
        holder["g"] = score(tok, eval_middle_pred(m, x[te_held], device), y[te_held])

    g_ts = profile_train_eval(name="geom", params=count_params(m), train_fn=_tg, eval_fn=_eg)

    torch.manual_seed(seed + 18)
    tf = ComposeTF(WORLD["d"]).to(device)

    def _tt():
        train_tf_supervised(tf, x[tr], y[tr], epochs, seed, device)

    def _et():
        holder["t"] = score(tok, eval_tf_supervised(tf, x[te_held], device), y[te_held])

    t_ts = profile_train_eval(name="tf", params=count_params(tf), train_fn=_tt, eval_fn=_et)
    del m, tf
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        "n_train": n_train,
        "epochs": epochs,
        "geom_acc80": holder["g"]["acc_cos80"],
        "tf_acc80": holder["t"]["acc_cos80"],
        "geom_cos": holder["g"]["emb_cos"],
        "tf_cos": holder["t"]["emb_cos"],
        "geom_time_space": g_ts,
        "tf_time_space": t_ts,
        "tied_or_geom_ahead": holder["g"]["acc_cos80"] + 1e-12 >= holder["t"]["acc_cos80"],
    }


def run_budget_sweep(words: Path, device, n_seeds: int) -> dict:
    """
    Grid over n_train × epochs. Minimal budget = smallest (n_train * epochs),
    then smaller n_train, then smaller epochs, where mean geom ≥ mean tf.
    Also: minimal cell where geom ≥ fair-budget TF baseline (published ~0.918).
    """
    grid_n = [500, 1000, 2500, 5000, 10000]
    grid_ep = [1, 2, 5, 10, 20]
    # published fair TF all_sup (continuity spine)
    fair_tf_baseline = 0.9182649266188804
    cells = []
    for n in grid_n:
        for ep in grid_ep:
            per_seed = [
                all_sup_at_budget(words, s, device, n, ep) for s in range(n_seeds)
            ]
            cell = {
                "n_train": n,
                "epochs": ep,
                "budget_units": n * ep,
                "geom_acc80": float(np.mean([c["geom_acc80"] for c in per_seed])),
                "tf_acc80": float(np.mean([c["tf_acc80"] for c in per_seed])),
                "geom_train_sec": float(
                    np.mean([c["geom_time_space"]["train_sec"] for c in per_seed])
                ),
                "tf_train_sec": float(
                    np.mean([c["tf_time_space"]["train_sec"] for c in per_seed])
                ),
                "geom_gpu_peak_mem_mb": float(
                    np.mean(
                        [
                            c["geom_time_space"]["gpu_peak_mem_mb"] or 0.0
                            for c in per_seed
                        ]
                    )
                )
                if per_seed[0]["geom_time_space"]["gpu_peak_mem_mb"] is not None
                else None,
                "tf_gpu_peak_mem_mb": float(
                    np.mean(
                        [c["tf_time_space"]["gpu_peak_mem_mb"] or 0.0 for c in per_seed]
                    )
                )
                if per_seed[0]["tf_time_space"]["gpu_peak_mem_mb"] is not None
                else None,
                "seeds": per_seed,
            }
            # Raw geom>=tf (includes both-near-zero). Meaningful = left the floor.
            cell["tied_or_geom_ahead"] = cell["geom_acc80"] + 1e-12 >= cell["tf_acc80"]
            cell["left_floor"] = max(cell["geom_acc80"], cell["tf_acc80"]) >= 0.10
            cell["meaningful_tie"] = bool(
                cell["tied_or_geom_ahead"] and cell["left_floor"]
            )
            cell["geom_reaches_fair_tf_baseline"] = (
                cell["geom_acc80"] + 1e-12 >= fair_tf_baseline
            )
            cells.append(cell)
            print(
                f"  budget n={n} ep={ep}: geom/tf={cell['geom_acc80']:.4f}/"
                f"{cell['tf_acc80']:.4f} train_s={cell['geom_train_sec']:.2f}/"
                f"{cell['tf_train_sec']:.2f} tie={cell['meaningful_tie']}",
                flush=True,
            )

    def pick(predicate, key_fn):
        cands = [c for c in cells if predicate(c)]
        if not cands:
            return None
        return min(cands, key=key_fn)

    key = lambda c: (c["budget_units"], c["n_train"], c["epochs"])
    # Prefer meaningful ties (exclude both≈0 floor); fall back to raw only if none.
    min_tie = pick(lambda c: c["meaningful_tie"], key) or pick(
        lambda c: c["tied_or_geom_ahead"], key
    )
    min_vs_fair_tf = pick(lambda c: c["geom_reaches_fair_tf_baseline"], key)

    return {
        "grid_n_train": grid_n,
        "grid_epochs": grid_ep,
        "n_seeds": n_seeds,
        "fair_tf_baseline_acc80": fair_tf_baseline,
        "cells": [
            {k: v for k, v in c.items() if k != "seeds"} for c in cells
        ],  # drop raw seeds for size
        "minimal_tie_same_budget": None
        if min_tie is None
        else {
            "n_train": min_tie["n_train"],
            "epochs": min_tie["epochs"],
            "budget_units": min_tie["budget_units"],
            "geom_acc80": min_tie["geom_acc80"],
            "tf_acc80": min_tie["tf_acc80"],
            "geom_train_sec": min_tie["geom_train_sec"],
            "tf_train_sec": min_tie["tf_train_sec"],
            "geom_gpu_peak_mem_mb": min_tie["geom_gpu_peak_mem_mb"],
            "tf_gpu_peak_mem_mb": min_tie["tf_gpu_peak_mem_mb"],
        },
        "minimal_geom_reaches_fair_tf_baseline": None
        if min_vs_fair_tf is None
        else {
            "n_train": min_vs_fair_tf["n_train"],
            "epochs": min_vs_fair_tf["epochs"],
            "budget_units": min_vs_fair_tf["budget_units"],
            "geom_acc80": min_vs_fair_tf["geom_acc80"],
            "tf_acc80": min_vs_fair_tf["tf_acc80"],
            "geom_train_sec": min_vs_fair_tf["geom_train_sec"],
            "tf_train_sec": min_vs_fair_tf["tf_train_sec"],
            "geom_gpu_peak_mem_mb": min_vs_fair_tf["geom_gpu_peak_mem_mb"],
            "tf_gpu_peak_mem_mb": min_vs_fair_tf["tf_gpu_peak_mem_mb"],
        },
    }


# ---------- proxy arms (LC / coding / CoT) ----------


def _icl_predict_seq_last(sx, sy, qx):
    """Procrustes on last-token compose demos (proxy ICL)."""
    return eval_procrustes_episodes(sx, sy, qx)


def run_proxy_arms(words: Path, seed: int, device, epochs: int = 12) -> dict:
    """
    Same four arm *regimes* on LC / coding / CoT proxies.

    all_sup: train on all recipes/data
    half_sup: train on even ids only; eval held
    half_icl: half_sup warmstart (TF) / Procrustes (geom) on held demos
    icl_only: Procrustes / meta-ICL-style few-shot without warmstart
    """
    tok, _ = build_open_english_tokenizer(
        words,
        WORLD["n_vocab"],
        WORLD["n_cabinets"],
        WORLD["n_slots"],
        WORLD["d"],
        seed,
    )
    maps = ortho_maps(WORLD["n_walks"], WORLD["d"], seed + 7)
    out: dict = {"seed": seed, "epochs": epochs}

    # ===== Long-context (T=32 representative; full T set only under all_sup) =====
    T = 32
    n = 4000
    te = 800
    # tag each sequence by walk id for half splits
    rng = np.random.default_rng(seed + T)
    d = tok.d
    n_walks = len(maps)
    words_list = list(tok.word_to_addr.keys())
    seq = np.zeros((n, T, d), dtype=np.float32)
    y = np.zeros((n, d), dtype=np.float32)
    wid = np.zeros(n, dtype=np.int64)
    for i in range(n):
        w = int(rng.integers(0, n_walks))
        wid[i] = w
        W = maps[w]
        wi = words_list[int(rng.integers(0, len(words_list)))]
        x0 = tok.compose(int(tok.word_to_addr[wi])).astype(np.float32)
        cur = x0 / (np.linalg.norm(x0) + 1e-8)
        for t in range(T):
            seq[i, t] = cur
            cur = apply_map(cur[None], W)[0].astype(np.float32)
        y[i] = cur

    train_w = set(range(0, n_walks, 2))
    held_w = set(range(n_walks)) - train_w
    # fixed split: last te = test pool; train from front filtered by arm
    te_idx = np.arange(n - te, n)
    tr_all = np.arange(0, n - te)
    tr_half = tr_all[np.isin(wid[tr_all], list(train_w))]
    te_held = te_idx[np.isin(wid[te_idx], list(held_w))]
    if len(te_held) < 50:
        te_held = te_idx  # fallback

    lc = {}
    # all_sup
    torch.manual_seed(seed)
    geom = GeomSeqLast(tok.d).to(device)
    tf = ComposeTF(tok.d, max_len=max(96, T + 8)).to(device)
    holder: dict = {}

    def tg():
        train_seq_pred(geom, seq[tr_all], y[tr_all], epochs, seed, device, False)

    def eg():
        holder["g"] = eval_seq_pred(geom, seq[te_held], y[te_held], device, False, tok)

    g_ts = profile_train_eval(name="geom", params=count_params(geom), train_fn=tg, eval_fn=eg)

    def tt():
        train_seq_pred(tf, seq[tr_all], y[tr_all], epochs, seed + 1, device, True)

    def et():
        holder["t"] = eval_seq_pred(tf, seq[te_held], y[te_held], device, True, tok)

    t_ts = profile_train_eval(name="tf", params=count_params(tf), train_fn=tt, eval_fn=et)
    lc["all_sup"] = {
        "geom": holder["g"],
        "tf": holder["t"],
        "time_space": {"geom": g_ts, "tf": t_ts},
    }

    # half_sup
    torch.manual_seed(seed + 2)
    geom = GeomSeqLast(tok.d).to(device)
    tf = ComposeTF(tok.d, max_len=max(96, T + 8)).to(device)
    holder = {}

    def tg2():
        train_seq_pred(geom, seq[tr_half], y[tr_half], epochs, seed, device, False)

    def eg2():
        holder["g"] = eval_seq_pred(geom, seq[te_held], y[te_held], device, False, tok)

    g_ts = profile_train_eval(name="geom", params=count_params(geom), train_fn=tg2, eval_fn=eg2)

    def tt2():
        train_seq_pred(tf, seq[tr_half], y[tr_half], epochs, seed + 1, device, True)

    def et2():
        holder["t"] = eval_seq_pred(tf, seq[te_held], y[te_held], device, True, tok)

    t_ts = profile_train_eval(name="tf", params=count_params(tf), train_fn=tt2, eval_fn=et2)
    lc["half_sup"] = {
        "geom": holder["g"],
        "tf": holder["t"],
        "time_space": {"geom": g_ts, "tf": t_ts},
    }

    # half_icl / icl_only via Procrustes on (x_last,y) demos from held walk
    k = 16
    n_eps = 128
    # build episodes from te_held using last token as x
    x_last = seq[:, -1]
    ep = build_episodes(
        x_last, y, wid, held_w, k, n_eps, np.random.default_rng(seed + 70)
    )
    if ep is None:
        lc["half_icl"] = {"skipped": True, "reason": "not enough held demos"}
        lc["icl_only"] = {"skipped": True, "reason": "not enough held demos"}
    else:
        sx, sy, qx, qy = ep
        holder = {}

        def tg3():
            holder["pred"] = _icl_predict_seq_last(sx, sy, qx)

        def eg3():
            holder["g"] = score(tok, holder["pred"], qy)

        g_ts = profile_train_eval(name="geom", params=0, train_fn=tg3, eval_fn=eg3)

        # TF half_icl: warmstart on half then meta ICL
        torch.manual_seed(seed + 5)
        tf_icl = ComposeTF(tok.d, max_len=2 * k + 1).to(device)
        holder_t: dict = {}

        def tt3():
            # warmstart single-step on half
            train_tf_supervised(
                tf_icl, x_last[tr_half], y[tr_half], max(5, epochs // 2), seed, device
            )
            train_tf_icl(
                tf_icl,
                x_last[tr_half],
                y[tr_half],
                wid[tr_half],
                train_w,
                k,
                max(10, epochs),
                32,
                seed + 9,
                device,
            )

        def et3():
            holder_t["t"] = score(tok, eval_tf_icl(tf_icl, sx, sy, qx, device), qy)

        t_ts = profile_train_eval(
            name="tf", params=count_params(tf_icl), train_fn=tt3, eval_fn=et3
        )
        lc["half_icl"] = {
            "geom": holder["g"],
            "tf": holder_t["t"],
            "time_space": {"geom": g_ts, "tf": t_ts},
        }

        # icl_only: Procrustes + TF meta without warmstart
        holder = {}

        def tg4():
            holder["pred"] = _icl_predict_seq_last(sx, sy, qx)

        def eg4():
            holder["g"] = score(tok, holder["pred"], qy)

        g_ts = profile_train_eval(name="geom", params=0, train_fn=tg4, eval_fn=eg4)
        torch.manual_seed(seed + 6)
        tf_only = ComposeTF(tok.d, max_len=2 * k + 1).to(device)
        holder_t = {}

        def tt4():
            train_tf_icl(
                tf_only,
                x_last[tr_half],
                y[tr_half],
                wid[tr_half],
                train_w,
                k,
                max(10, epochs),
                32,
                seed + 11,
                device,
            )

        def et4():
            holder_t["t"] = score(tok, eval_tf_icl(tf_only, sx, sy, qx, device), qy)

        t_ts = profile_train_eval(
            name="tf", params=count_params(tf_only), train_fn=tt4, eval_fn=et4
        )
        lc["icl_only"] = {
            "geom": holder["g"],
            "tf": holder_t["t"],
            "time_space": {"geom": g_ts, "tf": t_ts},
        }

    out["long_context_T32"] = {"T": T, "arms": lc}
    print(
        f"  proxy LC T=32 all g/t={lc['all_sup']['geom']['acc_cos80']:.3f}/"
        f"{lc['all_sup']['tf']['acc_cos80']:.3f} "
        f"half={lc['half_sup']['geom']['acc_cos80']:.3f}/"
        f"{lc['half_sup']['tf']['acc_cos80']:.3f}",
        flush=True,
    )
    del geom, tf
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ===== Coding: all_sup + half_sup (split by parity of index); ICL arms = K-shot linear -----
    seq_c, mask_c, y_valid, y_depth = make_coding(tok, n=6000, max_len=48, seed=seed)
    te_c = 1200
    tr_c = np.arange(0, len(seq_c) - te_c)
    te_ci = np.arange(len(seq_c) - te_c, len(seq_c))
    tr_half_c = tr_c[tr_c % 2 == 0]
    te_held_c = te_ci[te_ci % 2 == 1]

    def coding_arm(y_lab, n_classes, name):
        arms = {}
        # all_sup
        torch.manual_seed(seed + n_classes)
        g = GeomPoolClf(tok.d, n_classes).to(device)
        t = ComposeTFClf(tok.d, n_classes, max_len=64).to(device)
        h: dict = {}

        def tg():
            train_clf(g, seq_c[tr_c], mask_c[tr_c], y_lab[tr_c], epochs, seed, device)

        def eg():
            h["g"] = eval_clf(g, seq_c[te_held_c], mask_c[te_held_c], y_lab[te_held_c], device)

        g_ts = profile_train_eval(name="geom", params=count_params(g), train_fn=tg, eval_fn=eg)

        def tt():
            train_clf(t, seq_c[tr_c], mask_c[tr_c], y_lab[tr_c], epochs, seed + 1, device)

        def et():
            h["t"] = eval_clf(t, seq_c[te_held_c], mask_c[te_held_c], y_lab[te_held_c], device)

        t_ts = profile_train_eval(name="tf", params=count_params(t), train_fn=tt, eval_fn=et)
        arms["all_sup"] = {
            "geom_acc": h["g"],
            "tf_acc": h["t"],
            "time_space": {"geom": g_ts, "tf": t_ts},
        }

        # half_sup
        torch.manual_seed(seed + n_classes + 10)
        g = GeomPoolClf(tok.d, n_classes).to(device)
        t = ComposeTFClf(tok.d, n_classes, max_len=64).to(device)
        h = {}

        def tg2():
            train_clf(
                g, seq_c[tr_half_c], mask_c[tr_half_c], y_lab[tr_half_c], epochs, seed, device
            )

        def eg2():
            h["g"] = eval_clf(g, seq_c[te_held_c], mask_c[te_held_c], y_lab[te_held_c], device)

        g_ts = profile_train_eval(name="geom", params=count_params(g), train_fn=tg2, eval_fn=eg2)

        def tt2():
            train_clf(
                t,
                seq_c[tr_half_c],
                mask_c[tr_half_c],
                y_lab[tr_half_c],
                epochs,
                seed + 1,
                device,
            )

        def et2():
            h["t"] = eval_clf(t, seq_c[te_held_c], mask_c[te_held_c], y_lab[te_held_c], device)

        t_ts = profile_train_eval(name="tf", params=count_params(t), train_fn=tt2, eval_fn=et2)
        arms["half_sup"] = {
            "geom_acc": h["g"],
            "tf_acc": h["t"],
            "time_space": {"geom": g_ts, "tf": t_ts},
        }

        # half_icl: train on half, then K-shot adapt linear head on held demos (geom pool + TF)
        k_shot = 32
        # use first k of te_held as support, rest query
        support = te_held_c[:k_shot]
        query = te_held_c[k_shot:]
        torch.manual_seed(seed + 40)
        g = GeomPoolClf(tok.d, n_classes).to(device)
        t = ComposeTFClf(tok.d, n_classes, max_len=64).to(device)
        h = {}

        def tg3():
            train_clf(
                g, seq_c[tr_half_c], mask_c[tr_half_c], y_lab[tr_half_c], epochs, seed, device
            )
            # freeze backbone; fit new cls on support
            opt = torch.optim.AdamW(g.cls.parameters(), lr=5e-3)
            xt = torch.tensor(seq_c[support], device=device)
            mt = torch.tensor(mask_c[support], device=device)
            yt = torch.tensor(y_lab[support], dtype=torch.long, device=device)
            g.train()
            for _ in range(40):
                loss = F.cross_entropy(g(xt, mt), yt)
                opt.zero_grad()
                loss.backward()
                opt.step()

        def eg3():
            h["g"] = eval_clf(g, seq_c[query], mask_c[query], y_lab[query], device)

        g_ts = profile_train_eval(name="geom", params=count_params(g), train_fn=tg3, eval_fn=eg3)

        def tt3():
            train_clf(
                t,
                seq_c[tr_half_c],
                mask_c[tr_half_c],
                y_lab[tr_half_c],
                epochs,
                seed + 1,
                device,
            )
            opt = torch.optim.AdamW(t.cls.parameters(), lr=5e-3)
            xt = torch.tensor(seq_c[support], device=device)
            mt = torch.tensor(mask_c[support], device=device)
            yt = torch.tensor(y_lab[support], dtype=torch.long, device=device)
            t.train()
            for _ in range(40):
                loss = F.cross_entropy(t(xt, mt), yt)
                opt.zero_grad()
                loss.backward()
                opt.step()

        def et3():
            h["t"] = eval_clf(t, seq_c[query], mask_c[query], y_lab[query], device)

        t_ts = profile_train_eval(name="tf", params=count_params(t), train_fn=tt3, eval_fn=et3)
        arms["half_icl"] = {
            "geom_acc": h["g"],
            "tf_acc": h["t"],
            "time_space": {"geom": g_ts, "tf": t_ts},
            "k_shot": k_shot,
        }

        # icl_only: K-shot head from scratch (no half pretrain)
        torch.manual_seed(seed + 50)
        g = GeomPoolClf(tok.d, n_classes).to(device)
        t = ComposeTFClf(tok.d, n_classes, max_len=64).to(device)
        h = {}

        def tg4():
            opt = torch.optim.AdamW(g.parameters(), lr=5e-3)
            xt = torch.tensor(seq_c[support], device=device)
            mt = torch.tensor(mask_c[support], device=device)
            yt = torch.tensor(y_lab[support], dtype=torch.long, device=device)
            g.train()
            for _ in range(60):
                loss = F.cross_entropy(g(xt, mt), yt)
                opt.zero_grad()
                loss.backward()
                opt.step()

        def eg4():
            h["g"] = eval_clf(g, seq_c[query], mask_c[query], y_lab[query], device)

        g_ts = profile_train_eval(name="geom", params=count_params(g), train_fn=tg4, eval_fn=eg4)

        def tt4():
            opt = torch.optim.AdamW(t.parameters(), lr=5e-3)
            xt = torch.tensor(seq_c[support], device=device)
            mt = torch.tensor(mask_c[support], device=device)
            yt = torch.tensor(y_lab[support], dtype=torch.long, device=device)
            t.train()
            for _ in range(60):
                loss = F.cross_entropy(t(xt, mt), yt)
                opt.zero_grad()
                loss.backward()
                opt.step()

        def et4():
            h["t"] = eval_clf(t, seq_c[query], mask_c[query], y_lab[query], device)

        t_ts = profile_train_eval(name="tf", params=count_params(t), train_fn=tt4, eval_fn=et4)
        arms["icl_only"] = {
            "geom_acc": h["g"],
            "tf_acc": h["t"],
            "time_space": {"geom": g_ts, "tf": t_ts},
            "k_shot": k_shot,
        }
        print(
            f"  coding {name} all={arms['all_sup']['geom_acc']:.3f}/"
            f"{arms['all_sup']['tf_acc']:.3f} "
            f"half={arms['half_sup']['geom_acc']:.3f}/{arms['half_sup']['tf_acc']:.3f} "
            f"hicl={arms['half_icl']['geom_acc']:.3f}/{arms['half_icl']['tf_acc']:.3f} "
            f"icl0={arms['icl_only']['geom_acc']:.3f}/{arms['icl_only']['tf_acc']:.3f}",
            flush=True,
        )
        return arms

    out["coding"] = {
        "bracket_valid": coding_arm(y_valid, 2, "bracket_valid"),
        "nest_depth": coding_arm(y_depth, 4, "nest_depth"),
    }

    # ===== CoT 2-hop: all_sup / half_sup on shared recipe; ICL via Procrustes on (x,y) -----
    x, mid, y = make_cot(tok, maps, n=8000, seed=seed)
    te = 1500
    tr = np.arange(0, len(x) - te)
    te_i = np.arange(len(x) - te, len(x))
    # synthetic half: even indices "seen recipe batch"
    tr_half = tr[tr % 2 == 0]
    te_held = te_i[te_i % 2 == 1]
    cot = {}

    torch.manual_seed(seed)
    g = EmbMiddle(tok.d).to(device)
    t = ComposeTF(tok.d).to(device)
    h = {}

    def tg():
        train_middle(g, x[tr], y[tr], epochs, seed, device)

    def eg():
        h["g"] = score(tok, eval_middle_pred(g, x[te_held], device), y[te_held])

    g_ts = profile_train_eval(name="geom", params=count_params(g), train_fn=tg, eval_fn=eg)

    def tt():
        train_tf_supervised(t, x[tr], y[tr], epochs, seed, device)

    def et():
        h["t"] = score(tok, eval_tf_supervised(t, x[te_held], device), y[te_held])

    t_ts = profile_train_eval(name="tf", params=count_params(t), train_fn=tt, eval_fn=et)
    cot["all_sup"] = {
        "geom": h["g"],
        "tf": h["t"],
        "time_space": {"geom": g_ts, "tf": t_ts},
    }

    torch.manual_seed(seed + 3)
    g = EmbMiddle(tok.d).to(device)
    t = ComposeTF(tok.d).to(device)
    h = {}

    def tg2():
        train_middle(g, x[tr_half], y[tr_half], epochs, seed, device)

    def eg2():
        h["g"] = score(tok, eval_middle_pred(g, x[te_held], device), y[te_held])

    g_ts = profile_train_eval(name="geom", params=count_params(g), train_fn=tg2, eval_fn=eg2)

    def tt2():
        train_tf_supervised(t, x[tr_half], y[tr_half], epochs, seed, device)

    def et2():
        h["t"] = score(tok, eval_tf_supervised(t, x[te_held], device), y[te_held])

    t_ts = profile_train_eval(name="tf", params=count_params(t), train_fn=tt2, eval_fn=et2)
    cot["half_sup"] = {
        "geom": h["g"],
        "tf": h["t"],
        "time_space": {"geom": g_ts, "tf": t_ts},
    }

    # ICL arms on CoT: Procrustes / meta-TF on held (x,y) — shared recipe so ICL can work
    k = 32
    n_eps = 128
    # fake walk ids all 0 (shared recipe)
    wid0 = np.zeros(len(x), dtype=np.int64)
    ep = build_episodes(x, y, wid0, {0}, k, n_eps, np.random.default_rng(seed + 80))
    sx, sy, qx, qy = ep
    h = {}

    def tg3():
        h["pred"] = eval_procrustes_episodes(sx, sy, qx)

    def eg3():
        h["g"] = score(tok, h["pred"], qy)

    g_ts = profile_train_eval(name="geom", params=0, train_fn=tg3, eval_fn=eg3)
    torch.manual_seed(seed + 7)
    tf_icl = ComposeTF(tok.d, max_len=2 * k + 1).to(device)
    ht: dict = {}

    def tt3():
        train_tf_supervised(tf_icl, x[tr_half], y[tr_half], max(5, epochs // 2), seed, device)
        train_tf_icl(
            tf_icl, x[tr_half], y[tr_half], wid0[tr_half], {0}, k, max(10, epochs), 32, seed + 9, device
        )

    def et3():
        ht["t"] = score(tok, eval_tf_icl(tf_icl, sx, sy, qx, device), qy)

    t_ts = profile_train_eval(
        name="tf", params=count_params(tf_icl), train_fn=tt3, eval_fn=et3
    )
    cot["half_icl"] = {
        "geom": h["g"],
        "tf": ht["t"],
        "time_space": {"geom": g_ts, "tf": t_ts},
    }

    h = {}

    def tg4():
        h["pred"] = eval_procrustes_episodes(sx, sy, qx)

    def eg4():
        h["g"] = score(tok, h["pred"], qy)

    g_ts = profile_train_eval(name="geom", params=0, train_fn=tg4, eval_fn=eg4)
    torch.manual_seed(seed + 8)
    tf_only = ComposeTF(tok.d, max_len=2 * k + 1).to(device)
    ht = {}

    def tt4():
        train_tf_icl(
            tf_only, x[tr_half], y[tr_half], wid0[tr_half], {0}, k, max(10, epochs), 32, seed + 11, device
        )

    def et4():
        ht["t"] = score(tok, eval_tf_icl(tf_only, sx, sy, qx, device), qy)

    t_ts = profile_train_eval(
        name="tf", params=count_params(tf_only), train_fn=tt4, eval_fn=et4
    )
    cot["icl_only"] = {
        "geom": h["g"],
        "tf": ht["t"],
        "time_space": {"geom": g_ts, "tf": t_ts},
    }
    out["cot_2hop"] = {"arms": cot, "note": "shared recipe y=W1(W0 x); ICL on (x,y) demos"}
    print(
        f"  cot all={cot['all_sup']['geom']['acc_cos80']:.3f}/"
        f"{cot['all_sup']['tf']['acc_cos80']:.3f} "
        f"icl0={cot['icl_only']['geom']['acc_cos80']:.3f}/"
        f"{cot['icl_only']['tf']['acc_cos80']:.3f}",
        flush=True,
    )
    return out


def summarize_walk_runs(runs: list[dict]) -> dict:
    arms = {}
    for arm in ("all_sup", "half_sup", "half_icl", "icl_only"):
        arms[arm] = {
            "geom_acc80": mean_path(runs, f"{arm}.geom.acc_cos80"),
            "tf_acc80": mean_path(runs, f"{arm}.tf.acc_cos80"),
            "geom_cos": mean_path(runs, f"{arm}.geom.emb_cos"),
            "tf_cos": mean_path(runs, f"{arm}.tf.emb_cos"),
            "time_space": summarize_ts(runs, arm),
        }
    return {
        "params_middle": mean_path(runs, "params.emb_middle"),
        "params_tf": mean_path(runs, "params.compose_tf"),
        "param_ratio": mean_path(runs, "params.ratio_tf_over_middle"),
        "assignment_rt": mean_path(runs, "assignment_rt"),
        "arms": arms,
    }


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--words", default="/tmp/words_20k.txt")
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument(
        "--tier",
        choices=["light", "heavy", "arms", "budget", "proxies", "all"],
        default="all",
        help="light=arms on GPU1; heavy=budget+proxies on GPU0; or subset",
    )
    ap.add_argument(
        "--out",
        default=None,
        help="output JSON path (default by tier under public/data/)",
    )
    args = ap.parse_args()
    words = Path(args.words)
    if not words.exists():
        alt = root / "python" / "data" / "words_20k.txt"
        if alt.exists():
            words = alt
        else:
            raise SystemExit(f"words file not found: {args.words}")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    gpu = physical_gpu_info()
    print(json.dumps({"tier": args.tier, "device": str(device), "gpu": gpu}, indent=2), flush=True)

    t0 = time.time()
    payload: dict = {
        "title": "Arm time/space + train-budget tie (IMM-28)",
        "protocol": "fair_budget_walks_arm_profile",
        "tier": args.tier,
        "gpu": gpu,
        "world": WORLD,
        "public_beat_claim": False,
    }

    do_arms = args.tier in ("light", "arms", "all")
    do_budget = args.tier in ("heavy", "budget", "all")
    do_proxies = args.tier in ("heavy", "proxies", "all")

    if do_arms:
        print("=== Walk arms (all_sup / half_sup / half_icl / icl_only) ===", flush=True)
        runs = [run_walk_arms(words, s, device) for s in range(args.n_seeds)]
        payload["walk_arms"] = {
            "summary": summarize_walk_runs(runs),
            "runs": runs,
            "n_seeds": args.n_seeds,
        }

    if do_budget:
        print("=== Budget sweep (all_sup geom tie TF) ===", flush=True)
        payload["budget_sweep"] = run_budget_sweep(words, device, args.n_seeds)

    if do_proxies:
        print("=== Proxy arms (LC / coding / CoT) ===", flush=True)
        # one seed for proxies (heavy); mean not critical for regime shape
        payload["proxy_arms"] = run_proxy_arms(words, seed=0, device=device, epochs=12)

    payload["elapsed_sec"] = time.time() - t0
    payload["continuity_anchors"] = {
        "published_all_sup_geom_acc80": 0.9412173117078524,
        "published_all_sup_tf_acc80": 0.9182649266188804,
        "published_half_sup_geom_acc80": 0.0,
        "published_half_icl_geom_acc80": 0.5546875,
    }

    out = Path(args.out) if args.out else (
        root / "public" / "data" / f"experiment_arm_budget_tie_{args.tier}.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print(f"Wrote {out} ({payload['elapsed_sec']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
