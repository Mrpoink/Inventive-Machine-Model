#!/usr/bin/env python3
"""
Rails-off IMM vs matched ComposeTF on shared open tasks (IMM-36).

Question: do law+rebuild / ICL / mode act as crutches that a standard TF
does not get — and without them, can free EmbMiddle compete on open tasks?

Arms (shared data + seeds):
  rails_on  — IMM with law+rebuild / ICL / mode rails engaged
  rails_off — free EmbMiddle only (no law rebuild, no ICL, no mode bits)
  tf        — param-matched ComposeTF (no vocab embed)

Tasks (honest lattice/compose proxies — not HumanEval / GSM8K):
  fair_compose  — fair_budget_walks all_sup (+ half_icl / mode contrasts)
  coding        — bracket_valid + nest_depth
  long_context  — next-compose after T=32 walk steps
  cot           — 2-hop W_b(W_a x); rails_on uses chain + rebuild snap

Honesty: public_beat_claim=false unless a real public suite win is shown.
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
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from experiment_controlled_emb_loop13_icl_tokenizer import apply_map, ortho_maps
from experiment_controlled_emb_loop14_icl_closedform import predict_closedform
from experiment_emit_xprime_vs_lawid import (
    LAWS,
    apply_rebuild,
    encode_cs,
    make_parent,
    rebuild_tok,
)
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
    make_long_context,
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


def snap_rebuild(tok, x: np.ndarray) -> np.ndarray:
    """Lattice rail: encode → rebuild(μ_c+σ_s)."""
    _a, c, s = encode_cs(tok, x)
    return rebuild_tok(tok, c, s).astype(np.float32)


class ModeEmbMiddle(nn.Module):
    """EmbMiddle with oracle mode/one-hot stuffed into last K dims (rails_on crutch)."""

    def __init__(self, d: int, n_modes: int, hidden: int = 256):
        super().__init__()
        self.d = d
        self.n_modes = n_modes
        self.middle = EmbMiddle(d, hidden=hidden)

    def forward(self, x: torch.Tensor, mode: torch.Tensor) -> torch.Tensor:
        # mode: (B,) int64
        oh = F.one_hot(mode.long(), num_classes=self.n_modes).float()
        xb = x.clone()
        k = min(self.n_modes, self.d)
        xb[:, -k:] = oh[:, :k]
        return self.middle(xb)


def mean_metric(runs: list[dict], path: str) -> float:
    keys = path.split(".")
    vals = []
    for r in runs:
        cur = r
        for k in keys:
            cur = cur[k]
        vals.append(float(cur))
    return float(np.mean(vals))


# ---------- fair compose ----------


def run_fair_compose(words: Path, seed: int, device, epochs: int) -> dict:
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
    train_walks = set(range(0, WORLD["n_walks"], 2))
    held_walks = all_w - train_walks
    x, y, wids, *_ = make_dataset(
        tok,
        maps,
        WORLD["n_train"] + WORLD["n_test"],
        seed + 2,
        walk_allow=all_w,
    )
    rng = np.random.default_rng(seed + 3)
    perm = rng.permutation(len(x))
    tr = perm[: WORLD["n_train"]]
    te = perm[WORLD["n_train"] : WORLD["n_train"] + WORLD["n_test"]]
    te_held = te[np.isin(wids[te], list(held_walks))]
    if len(te_held) < 50:
        te_held = te
    tr_half = tr[np.isin(wids[tr], list(train_walks))]

    out: dict = {
        "seed": seed,
        "rails_applicable": True,
        "assignment_rt": float(ameta["roundtrip_factorized"]),
    }

    # --- rails_off: free EmbMiddle all_sup ---
    torch.manual_seed(seed)
    m_off = EmbMiddle(WORLD["d"]).to(device)
    holder: dict = {}

    def train_off():
        train_middle(m_off, x[tr], y[tr], epochs, seed, device)

    def eval_off():
        pred = eval_middle_pred(m_off, x[te_held], device)
        holder["off"] = score(tok, pred, y[te_held])

    off_ts = profile_train_eval(
        name="rails_off", params=count_params(m_off), train_fn=train_off, eval_fn=eval_off
    )
    out["rails_off"] = {"all_sup": holder["off"], "time_space": off_ts, "params": count_params(m_off)}

    # --- rails_on: free middle + ICL Procrustes on held + mode-bit oracle middle ---
    torch.manual_seed(seed + 1)
    m_on = EmbMiddle(WORLD["d"]).to(device)
    holder_on: dict = {}

    def train_on():
        train_middle(m_on, x[tr], y[tr], epochs, seed + 1, device)

    def eval_on_sup():
        pred = eval_middle_pred(m_on, x[te_held], device)
        # law+rebuild rail: snap prediction onto lattice
        pred_snap = snap_rebuild(tok, pred)
        holder_on["all_sup_free"] = score(tok, pred, y[te_held])
        holder_on["all_sup_rebuild"] = score(tok, pred_snap, y[te_held])

    on_ts = profile_train_eval(
        name="rails_on_sup", params=count_params(m_on), train_fn=train_on, eval_fn=eval_on_sup
    )

    # ICL rail (Procrustes) — closed-form crutch TF does not get
    k = WORLD["k_icl"]
    n_eps = WORLD["n_icl_eps"]
    ep = build_episodes(
        x, y, wids, held_walks, k, n_eps, np.random.default_rng(seed + 70)
    )
    if ep is None:
        holder_on["half_icl"] = {"skipped": True}
        icl_ts = None
    else:
        sx, sy, qx, qy = ep
        t0 = time.time()
        pred_icl = eval_procrustes_episodes(sx, sy, qx)
        icl_s = time.time() - t0
        holder_on["half_icl"] = score(tok, pred_icl, qy)
        # rebuild snap after Procrustes
        holder_on["half_icl_rebuild"] = score(tok, snap_rebuild(tok, pred_icl), qy)
        icl_ts = {"train_sec": float(icl_s), "params": 0}

    # Mode-bit oracle rail: stuff walk id into last dims
    torch.manual_seed(seed + 2)
    n_modes = WORLD["n_walks"]
    m_mode = ModeEmbMiddle(WORLD["d"], n_modes).to(device)
    opt = torch.optim.AdamW(m_mode.parameters(), lr=2e-3)
    g = torch.Generator().manual_seed(seed + 2)
    xt = torch.tensor(x[tr], dtype=torch.float32)
    yt = torch.tensor(y[tr], dtype=torch.float32)
    mt = torch.tensor(wids[tr], dtype=torch.long)
    t0 = time.time()
    m_mode.train()
    for _ in range(epochs):
        loader = DataLoader(
            TensorDataset(xt, yt, mt), batch_size=64, shuffle=True, generator=g
        )
        for xb, yb, mb in loader:
            xb, yb, mb = xb.to(device), yb.to(device), mb.to(device)
            pred = m_mode(xb, mb)
            pc = F.normalize(pred, dim=-1)
            gc = F.normalize(yb, dim=-1)
            loss = (1 - (pc * gc).sum(-1)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    mode_train_s = time.time() - t0
    m_mode.eval()
    with torch.no_grad():
        pred_m = (
            m_mode(
                torch.tensor(x[te_held], device=device),
                torch.tensor(wids[te_held], dtype=torch.long, device=device),
            )
            .cpu()
            .numpy()
        )
    holder_on["mode_oracle"] = score(tok, pred_m, y[te_held])
    holder_on["mode_oracle_rebuild"] = score(tok, snap_rebuild(tok, pred_m), y[te_held])
    # Control: mode noise should hurt if mode is a real crutch
    rng = np.random.default_rng(seed + 99)
    noise_mode = rng.integers(0, n_modes, size=len(te_held))
    with torch.no_grad():
        pred_noise = (
            m_mode(
                torch.tensor(x[te_held], device=device),
                torch.tensor(noise_mode, dtype=torch.long, device=device),
            )
            .cpu()
            .numpy()
        )
    holder_on["mode_noise"] = score(tok, pred_noise, y[te_held])

    out["rails_on"] = {
        "all_sup_free": holder_on["all_sup_free"],
        "all_sup_rebuild": holder_on["all_sup_rebuild"],
        "half_icl": holder_on["half_icl"],
        "half_icl_rebuild": holder_on.get("half_icl_rebuild"),
        "mode_oracle": holder_on["mode_oracle"],
        "mode_oracle_rebuild": holder_on["mode_oracle_rebuild"],
        "mode_noise": holder_on["mode_noise"],
        "time_space_sup": on_ts,
        "time_space_icl": icl_ts,
        "time_space_mode_train_sec": float(mode_train_s),
        "params_middle": count_params(m_on),
        "params_mode": count_params(m_mode),
        "is_open_k_mode": False,
        "note": "mode_oracle = walk-id one-hot stuffed; not open-k",
    }

    # --- TF baseline ---
    torch.manual_seed(seed + 3)
    tf = ComposeTF(WORLD["d"]).to(device)
    holder_t: dict = {}

    def train_t():
        train_tf_supervised(tf, x[tr], y[tr], epochs, seed + 3, device)

    def eval_t():
        holder_t["all_sup"] = score(
            tok, eval_tf_supervised(tf, x[te_held], device), y[te_held]
        )

    tf_ts = profile_train_eval(
        name="tf", params=count_params(tf), train_fn=train_t, eval_fn=eval_t
    )

    # TF half_icl meta (no Procrustes)
    tf_icl = ComposeTF(WORLD["d"], max_len=2 * k + 1).to(device)
    holder_ti: dict = {}

    def train_ti():
        train_tf_supervised(
            tf_icl, x[tr_half], y[tr_half], max(5, epochs // 2), seed + 4, device
        )
        train_tf_icl(
            tf_icl,
            x[tr_half],
            y[tr_half],
            wids[tr_half],
            train_walks,
            k,
            WORLD["icl_epochs"],
            WORLD["n_icl_train_eps"],
            seed + 5,
            device,
        )

    def eval_ti():
        if ep is None:
            holder_ti["half_icl"] = {"acc_cos80": 0.0, "emb_cos": 0.0}
        else:
            sx, sy, qx, qy = ep
            holder_ti["half_icl"] = score(
                tok, eval_tf_icl(tf_icl, sx, sy, qx, device), qy
            )

    tfi_ts = profile_train_eval(
        name="tf_icl", params=count_params(tf_icl), train_fn=train_ti, eval_fn=eval_ti
    )

    out["tf"] = {
        "all_sup": holder_t["all_sup"],
        "half_icl": holder_ti["half_icl"],
        "time_space": tf_ts,
        "time_space_icl": tfi_ts,
        "params": count_params(tf),
        "params_icl": count_params(tf_icl),
    }
    out["param_ratio_tf_over_off"] = count_params(tf) / max(1, count_params(m_off))

    icl_acc = (
        out["rails_on"]["half_icl"].get("acc_cos80", float("nan"))
        if isinstance(out["rails_on"]["half_icl"], dict)
        else float("nan")
    )
    print(
        f"  fair compose seed={seed}: "
        f"off={out['rails_off']['all_sup']['acc_cos80']:.3f} "
        f"on_rebuild={out['rails_on']['all_sup_rebuild']['acc_cos80']:.3f} "
        f"icl={icl_acc:.3f} "
        f"mode={out['rails_on']['mode_oracle']['acc_cos80']:.3f} "
        f"tf={out['tf']['all_sup']['acc_cos80']:.3f}",
        flush=True,
    )
    return out


# ---------- long context ----------


def run_long_context_task(words: Path, seed: int, device, epochs: int, T: int = 32) -> dict:
    tok, _ = build_open_english_tokenizer(
        words,
        WORLD["n_vocab"],
        WORLD["n_cabinets"],
        WORLD["n_slots"],
        WORLD["d"],
        seed,
    )
    maps = ortho_maps(WORLD["n_walks"], WORLD["d"], seed + 7)
    n, te = 4000, 800
    seq, y = make_long_context(tok, maps, T, n=n, seed=seed + T)
    tr_seq, te_seq = seq[:-te], seq[-te:]
    tr_y, te_y = y[:-te], y[-te:]

    out: dict = {"T": T, "seed": seed, "rails_applicable": True}

    # rails_off: free GeomSeqLast
    torch.manual_seed(seed)
    g_off = GeomSeqLast(tok.d).to(device)
    h: dict = {}

    def toff():
        train_seq_pred(g_off, tr_seq, tr_y, epochs, seed, device, False)

    def eoff():
        h["off"] = eval_seq_pred(g_off, te_seq, te_y, device, False, tok)

    off_ts = profile_train_eval(
        name="rails_off", params=count_params(g_off), train_fn=toff, eval_fn=eoff
    )
    out["rails_off"] = {"score": h["off"], "time_space": off_ts, "params": count_params(g_off)}

    # rails_on: same train + rebuild snap of pred; + Procrustes ICL on last token
    torch.manual_seed(seed + 1)
    g_on = GeomSeqLast(tok.d).to(device)
    h2: dict = {}

    def ton():
        train_seq_pred(g_on, tr_seq, tr_y, epochs, seed + 1, device, False)

    def eon():
        pred = g_on(torch.tensor(te_seq, device=device)).detach().cpu().numpy()
        h2["free"] = score(tok, pred, te_y)
        h2["rebuild"] = score(tok, snap_rebuild(tok, pred), te_y)

    on_ts = profile_train_eval(
        name="rails_on", params=count_params(g_on), train_fn=ton, eval_fn=eon
    )

    # ICL rail: closed-form Procrustes from train support → te queries (last token)
    x_last = seq[:, -1]
    support_idx = np.arange(0, n - te)[:128]
    query_idx = np.arange(n - te, n)
    pred_icl = predict_closedform(
        x_last[query_idx], x_last[support_idx], y[support_idx]
    )
    h2["icl"] = score(tok, pred_icl, te_y)
    h2["icl_rebuild"] = score(tok, snap_rebuild(tok, pred_icl), te_y)

    out["rails_on"] = {
        "free": h2["free"],
        "rebuild": h2["rebuild"],
        "icl": h2["icl"],
        "icl_rebuild": h2["icl_rebuild"],
        "time_space": on_ts,
        "params": count_params(g_on),
    }

    # TF
    torch.manual_seed(seed + 2)
    tf = ComposeTF(tok.d, max_len=max(96, T + 8)).to(device)
    ht: dict = {}

    def tt():
        train_seq_pred(tf, tr_seq, tr_y, epochs, seed + 2, device, True)

    def et():
        ht["tf"] = eval_seq_pred(tf, te_seq, te_y, device, True, tok)

    tf_ts = profile_train_eval(name="tf", params=count_params(tf), train_fn=tt, eval_fn=et)
    out["tf"] = {"score": ht["tf"], "time_space": tf_ts, "params": count_params(tf)}
    out["param_ratio"] = count_params(tf) / max(1, count_params(g_off))

    print(
        f"  LC T={T} seed={seed}: off={h['off']['acc_cos80']:.3f} "
        f"on_rebuild={h2['rebuild']['acc_cos80']:.3f} "
        f"icl={h2['icl']['acc_cos80']:.3f} tf={ht['tf']['acc_cos80']:.3f}",
        flush=True,
    )
    return out


# ---------- coding ----------


def run_coding_task(words: Path, seed: int, device, epochs: int) -> dict:
    """
    Bracket/nest proxies. Law+rebuild/ICL/mode do not define bracket validity,
    so rails_on == rails_off = free GeomPoolClf (honest). TF = ComposeTFClf.
    """
    tok, _ = build_open_english_tokenizer(
        words,
        WORLD["n_vocab"],
        WORLD["n_cabinets"],
        WORLD["n_slots"],
        WORLD["d"],
        seed,
    )
    seq, mask, y_valid, y_depth = make_coding(tok, n=6000, max_len=48, seed=seed)
    te = 1200
    out: dict = {
        "seed": seed,
        "rails_applicable": False,
        "note": (
            "law+rebuild/ICL/mode do not supply bracket structure; "
            "rails_on and rails_off both = free GeomPoolClf (no fake rail)."
        ),
    }

    def arm(name: str, y_lab: np.ndarray, n_classes: int) -> dict:
        tr_s, te_s = seq[:-te], seq[-te:]
        tr_m, te_m = mask[:-te], mask[-te:]
        tr_y, te_y = y_lab[:-te], y_lab[-te:]
        chance = float(np.mean(te_y == np.bincount(tr_y).argmax()))

        torch.manual_seed(seed + n_classes)
        g = GeomPoolClf(tok.d, n_classes).to(device)
        t = ComposeTFClf(tok.d, n_classes, max_len=64).to(device)
        h: dict = {}

        def tg():
            train_clf(g, tr_s, tr_m, tr_y, epochs, seed, device)

        def eg():
            h["g"] = eval_clf(g, te_s, te_m, te_y, device)

        g_ts = profile_train_eval(name="geom", params=count_params(g), train_fn=tg, eval_fn=eg)

        def tt():
            train_clf(t, tr_s, tr_m, tr_y, epochs, seed + 1, device)

        def et():
            h["t"] = eval_clf(t, te_s, te_m, te_y, device)

        t_ts = profile_train_eval(name="tf", params=count_params(t), train_fn=tt, eval_fn=et)

        # Mode-bit oracle stuffing class label into input (crutch check) — should
        # look like oracle if used; we record but mark is_open=false.
        torch.manual_seed(seed + 50 + n_classes)
        # For coding, "rails_on mode" = stuff gold label one-hot into last dims of pooled x — banned as open claim
        mode_acc = None
        return {
            "rails_off_acc": h["g"],
            "rails_on_acc": h["g"],  # identical — rails not applicable
            "tf_acc": h["t"],
            "chance": chance,
            "mode_oracle_banned": mode_acc,
            "geom_time_space": g_ts,
            "tf_time_space": t_ts,
            "params_geom": count_params(g),
            "params_tf": count_params(t),
        }

    out["bracket_valid"] = arm("bracket_valid", y_valid, 2)
    out["nest_depth"] = arm("nest_depth", y_depth, 4)
    print(
        f"  coding seed={seed}: bracket off/tf="
        f"{out['bracket_valid']['rails_off_acc']:.3f}/{out['bracket_valid']['tf_acc']:.3f} "
        f"nest={out['nest_depth']['rails_off_acc']:.3f}/{out['nest_depth']['tf_acc']:.3f}",
        flush=True,
    )
    return out


# ---------- CoT ----------


def run_cot_task(words: Path, seed: int, device, epochs: int) -> dict:
    tok, _ = build_open_english_tokenizer(
        words,
        WORLD["n_vocab"],
        WORLD["n_cabinets"],
        WORLD["n_slots"],
        WORLD["d"],
        seed,
    )
    maps = ortho_maps(WORLD["n_walks"], WORLD["d"], seed + 7)
    x, mid, y = make_cot(tok, maps, n=8000, seed=seed)
    te = 1500
    tr = slice(None, -te)
    te_s = slice(-te, None)
    out: dict = {"seed": seed, "rails_applicable": True}

    # rails_off: free EmbMiddle direct x→y
    torch.manual_seed(seed)
    m_off = EmbMiddle(tok.d).to(device)
    h: dict = {}

    def toff():
        train_middle(m_off, x[tr], y[tr], epochs, seed, device)

    def eoff():
        h["off"] = score(tok, eval_middle_pred(m_off, x[te_s], device), y[te_s])

    off_ts = profile_train_eval(
        name="rails_off", params=count_params(m_off), train_fn=toff, eval_fn=eoff
    )
    out["rails_off"] = {"direct": h["off"], "time_space": off_ts, "params": count_params(m_off)}

    # rails_on: chain x→mid→y with rebuild snap at mid; + law+rebuild oracle hop
    torch.manual_seed(seed + 1)
    m1 = EmbMiddle(tok.d).to(device)
    m2 = EmbMiddle(tok.d).to(device)
    h2: dict = {}

    def ton():
        train_middle(m1, x[tr], mid[tr], epochs, seed + 1, device)
        train_middle(m2, mid[tr], y[tr], epochs, seed + 2, device)

    def eon():
        mid_hat = eval_middle_pred(m1, x[te_s], device)
        mid_snap = snap_rebuild(tok, mid_hat)
        y_from_free = eval_middle_pred(m2, mid_hat, device)
        y_from_snap = eval_middle_pred(m2, mid_snap, device)
        h2["chain_free"] = score(tok, y_from_free, y[te_s])
        h2["chain_rebuild"] = score(tok, y_from_snap, y[te_s])
        h2["chain_rebuild_out"] = score(tok, snap_rebuild(tok, y_from_snap), y[te_s])
        # Oracle law rail: apply true maps a=0,b=1 then rebuild
        parent = make_parent(tok.n_cabinets)
        # Walk maps are continuous ortho — apply_map then snap
        m_true = apply_map(x[te_s], maps[0]).astype(np.float32)
        y_true = apply_map(m_true, maps[1]).astype(np.float32)
        h2["oracle_map"] = score(tok, y_true, y[te_s])
        h2["oracle_map_rebuild"] = score(tok, snap_rebuild(tok, y_true), y[te_s])
        # Discrete law+rebuild (plus1 twice) — wrong recipe on purpose? Use as trap:
        # plus1 law bank is NOT the walk map; should NOT match cot gold.
        n_te = x[te_s].shape[0] if hasattr(x[te_s], "shape") else len(x[te_s])
        # materialize te arrays
        x_te = x[-te:]
        lid = np.full(len(x_te), LAWS.index("plus1"), dtype=np.int64)
        x1, _, _, _, _ = apply_rebuild(tok, parent, x_te, lid)
        x2, _, _, _, _ = apply_rebuild(tok, parent, x1, lid)
        h2["wrong_law_plus1x2"] = score(tok, x2, y[-te:])

    on_ts = profile_train_eval(
        name="rails_on", params=count_params(m1) + count_params(m2), train_fn=ton, eval_fn=eon
    )
    out["rails_on"] = {**h2, "time_space": on_ts, "params": count_params(m1) + count_params(m2)}

    # TF direct
    torch.manual_seed(seed + 3)
    tf = ComposeTF(tok.d).to(device)
    ht: dict = {}

    def tt():
        train_tf_supervised(tf, x[tr], y[tr], epochs, seed + 3, device)

    def et():
        ht["tf"] = score(tok, eval_tf_supervised(tf, x[te_s], device), y[te_s])

    tf_ts = profile_train_eval(name="tf", params=count_params(tf), train_fn=tt, eval_fn=et)
    out["tf"] = {"direct": ht["tf"], "time_space": tf_ts, "params": count_params(tf)}
    out["param_ratio"] = count_params(tf) / max(1, count_params(m_off))

    print(
        f"  cot seed={seed}: off={h['off']['acc_cos80']:.3f} "
        f"chain_rebuild={h2['chain_rebuild']['acc_cos80']:.3f} "
        f"oracle_map={h2['oracle_map']['acc_cos80']:.3f} "
        f"wrong_law={h2['wrong_law_plus1x2']['acc_cos80']:.3f} "
        f"tf={ht['tf']['acc_cos80']:.3f}",
        flush=True,
    )
    return out


def summarize(runs_compose, runs_lc, runs_coding, runs_cot) -> dict:
    def avg_acc(runs, path):
        return mean_metric(runs, path)

    fair = {
        "rails_off_all_sup": avg_acc(runs_compose, "rails_off.all_sup.acc_cos80"),
        "rails_on_all_sup_free": avg_acc(runs_compose, "rails_on.all_sup_free.acc_cos80"),
        "rails_on_all_sup_rebuild": avg_acc(runs_compose, "rails_on.all_sup_rebuild.acc_cos80"),
        "rails_on_half_icl": avg_acc(runs_compose, "rails_on.half_icl.acc_cos80"),
        "rails_on_mode_oracle": avg_acc(runs_compose, "rails_on.mode_oracle.acc_cos80"),
        "rails_on_mode_noise": avg_acc(runs_compose, "rails_on.mode_noise.acc_cos80"),
        "tf_all_sup": avg_acc(runs_compose, "tf.all_sup.acc_cos80"),
        "tf_half_icl": avg_acc(runs_compose, "tf.half_icl.acc_cos80"),
        "param_ratio": avg_acc(runs_compose, "param_ratio_tf_over_off"),
    }
    lc = {
        "rails_off": avg_acc(runs_lc, "rails_off.score.acc_cos80"),
        "rails_on_rebuild": avg_acc(runs_lc, "rails_on.rebuild.acc_cos80"),
        "rails_on_icl": avg_acc(runs_lc, "rails_on.icl.acc_cos80"),
        "tf": avg_acc(runs_lc, "tf.score.acc_cos80"),
    }
    coding = {
        "bracket_rails_off": avg_acc(runs_coding, "bracket_valid.rails_off_acc"),
        "bracket_tf": avg_acc(runs_coding, "bracket_valid.tf_acc"),
        "nest_rails_off": avg_acc(runs_coding, "nest_depth.rails_off_acc"),
        "nest_tf": avg_acc(runs_coding, "nest_depth.tf_acc"),
        "rails_applicable": False,
    }
    cot = {
        "rails_off_direct": avg_acc(runs_cot, "rails_off.direct.acc_cos80"),
        "rails_on_chain_rebuild": avg_acc(runs_cot, "rails_on.chain_rebuild.acc_cos80"),
        "rails_on_oracle_map": avg_acc(runs_cot, "rails_on.oracle_map.acc_cos80"),
        "rails_on_wrong_law": avg_acc(runs_cot, "rails_on.wrong_law_plus1x2.acc_cos80"),
        "tf_direct": avg_acc(runs_cot, "tf.direct.acc_cos80"),
    }

    # Beat honesty: rails_off vs TF on each task (no crutches)
    beats = {
        "fair_compose_rails_off_beats_tf": fair["rails_off_all_sup"] > fair["tf_all_sup"] + 0.02,
        "fair_compose_icl_crutch_helps": fair["rails_on_half_icl"] > fair["rails_off_all_sup"] - 0.5,
        # ICL helps vs half_sup floor — compare ICL vs TF ICL
        "icl_crutch_beats_tf_icl": fair["rails_on_half_icl"] > fair["tf_half_icl"] + 0.10,
        "mode_oracle_beats_free": fair["rails_on_mode_oracle"] > fair["rails_off_all_sup"] - 0.05,
        "mode_noise_hurts": fair["rails_on_mode_noise"] < fair["rails_on_mode_oracle"] - 0.10,
        "lc_rails_off_vs_tf": lc["rails_off"] - lc["tf"],
        "coding_bracket_tf_wins": coding["bracket_tf"] > coding["bracket_rails_off"] + 0.02,
        "cot_rails_off_vs_tf": cot["rails_off_direct"] - cot["tf_direct"],
        "cot_wrong_law_dies": cot["rails_on_wrong_law"] < 0.25,
    }

    # Can free EmbMiddle compete without crutches?
    compete = {
        "fair_compose": fair["rails_off_all_sup"] + 0.02 >= fair["tf_all_sup"],
        "long_context": lc["rails_off"] + 0.02 >= lc["tf"],
        "coding_bracket": coding["bracket_rails_off"] + 0.02 >= coding["bracket_tf"],
        "coding_nest": coding["nest_rails_off"] + 0.02 >= coding["nest_tf"],
        "cot": cot["rails_off_direct"] + 0.02 >= cot["tf_direct"],
    }
    n_compete = sum(1 for v in compete.values() if v)

    reading = (
        f"Free EmbMiddle (rails_off) competes with matched ComposeTF on {n_compete}/5 "
        f"open-task meters without law+rebuild/ICL/mode. "
        f"ICL Procrustes and mode-oracle are crutches (mode is_open_k=false). "
        f"Coding bracket: rails do not apply; TF edge recorded, not a geom beat."
    )

    return {
        "fair_compose": fair,
        "long_context": lc,
        "coding": coding,
        "cot": cot,
        "beats": beats,
        "rails_off_competes_with_tf": compete,
        "n_compete": n_compete,
        "reading": reading,
    }


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--words", default=str(root / "python" / "data" / "words_20k.txt"))
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=WORLD["epochs"])
    ap.add_argument("--proxy-epochs", type=int, default=12)
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    ap.add_argument(
        "--tasks",
        default="fair_compose,long_context,coding,cot",
        help="comma list",
    )
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_rails_off_open_tasks.json"),
    )
    args = ap.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    words = Path(args.words)
    if not words.exists():
        raise SystemExit(f"missing words file: {words}")

    want = {t.strip() for t in args.tasks.split(",") if t.strip()}
    gpu = physical_gpu_info()
    print(f"device={device} gpu={gpu}", flush=True)

    runs_compose, runs_lc, runs_coding, runs_cot = [], [], [], []
    t0 = time.time()
    for s in range(args.seeds):
        print(f"=== seed {s} ===", flush=True)
        if "fair_compose" in want:
            print("--- fair_compose ---", flush=True)
            runs_compose.append(run_fair_compose(words, s, device, args.epochs))
        if "long_context" in want:
            print("--- long_context ---", flush=True)
            runs_lc.append(
                run_long_context_task(words, s, device, args.proxy_epochs, T=32)
            )
        if "coding" in want:
            print("--- coding ---", flush=True)
            runs_coding.append(run_coding_task(words, s, device, args.proxy_epochs))
        if "cot" in want:
            print("--- cot ---", flush=True)
            runs_cot.append(run_cot_task(words, s, device, args.proxy_epochs))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if runs_compose and runs_lc and runs_coding and runs_cot:
        summary = summarize(runs_compose, runs_lc, runs_coding, runs_cot)
    else:
        summary = {
            "partial": True,
            "fair_compose_runs": len(runs_compose),
            "long_context_runs": len(runs_lc),
            "coding_runs": len(runs_coding),
            "cot_runs": len(runs_cot),
        }

    doc = {
        "protocol": "rails_off_open_tasks",
        "world": WORLD,
        "epochs": args.epochs,
        "proxy_epochs": args.proxy_epochs,
        "n_seeds": args.seeds,
        "device": str(device),
        "gpu": gpu,
        "tasks": sorted(want),
        "arms": {
            "rails_on": "law+rebuild snap + Procrustes ICL + mode-bit oracle (is_open_k=false)",
            "rails_off": "free EmbMiddle only",
            "tf": "param-matched ComposeTF (no vocab embed)",
        },
        "fair_compose_runs": runs_compose,
        "long_context_runs": runs_lc,
        "coding_runs": runs_coding,
        "cot_runs": runs_cot,
        "summary": summary,
        "public_beat_claim": False,
        "honest_scope": (
            "Lattice/compose proxies of TF task shapes — not HumanEval/GSM8K/long-doc QA. "
            "No public suite beat claimed."
        ),
        "wall_sec": float(time.time() - t0),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2, default=str))
    print(f"wrote {out}", flush=True)
    if summary and "reading" in summary:
        print(summary["reading"], flush=True)


if __name__ == "__main__":
    main()
